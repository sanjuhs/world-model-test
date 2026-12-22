"""Synthetic checks only. The actual held-out data is never opened in this suite."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import numpy as np
import torch

from curriculum import loader
from . import final_exam as exam
from .progression import ProgressiveLM, evaluate


def synthetic():
    ids = np.array([4, 5] * 80 + [loader.EOS])
    short = np.array([7, 5, loader.EOS])
    pairs = list(loader.windows(ids, "lm", 128)) + list(loader.windows(short, "qa", 128))
    x, y = loader._pad(pairs)
    prose = np.broadcast_to(np.array([True, True, False])[:, None], y.shape)
    return [(torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(prose[y != loader.IGNORE]))]


class FinalExamTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(8)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(exam, "RUNS", self.root))
        self.enterContext(patch.object(exam, "OUT", self.root / "output"))
        self.enterContext(patch.object(loader, "DATA", self.root))

    def test_missing_or_incomplete_cohort_opens_no_data(self):
        (self.root/"manifest.json").write_text("{}")
        folder = self.root/exam.PRIMARY
        folder.mkdir()
        for k in exam.KINDS:
            for seed in exam.SEEDS:
                path = folder/f"{k}_{seed}_s4.pt"
                path.with_suffix(".json").touch()
                path.touch()
        with patch.object(exam, "inputs") as inputs, patch.object(exam, "dataset") as dataset:
            path.unlink()
            with self.assertRaisesRegex(exam.Locked, "1 of 12"):
                exam.run([])
            path.touch()
            with patch.object(exam, "complete", side_effect=[None]*11+[exam.Locked("invalid last")]):
                with self.assertRaisesRegex(exam.Locked, "invalid last"):
                    exam.run([])
            inputs.assert_not_called()
            dataset.assert_not_called()

    def test_real_checkpoint_layout_and_smoke_rejection(self):
        kind = "C"
        net = ProgressiveLM(kind, 64, 8)
        manifest = {"parts": {}}
        for i in exam.STAGES:
            manifest["parts"][f"train_{i}"] = {"tokens": 300+i}
            manifest["parts"][f"val_{i}"] = {"tokens": 25}
            settings = dict(width=64, fixed_depth=0, batch=24, limit=None, tag=exam.PRIMARY,
                            final_only=False)
            report = dict(kind=kind, seed=101, stage=i, width=64, depth=2*i, settings=settings,
                          steps=10, history=[dict(step=10, tokens=300+i)], targets=300+i,
                          validation=dict(targets=25), sha256={"manifest.json": "hash"},
                          parameters=sum(p.numel() for p in net.parameters()))
            path = self.root / f"C_101_s{i}.json"
            path.write_text(json.dumps(report))
        torch.save(dict(kind=kind, seed=101, stage=4, width=64, depth=8, weights=net.state_dict()),
                   path.with_suffix(".pt"))
        _, record = exam.complete(path.with_suffix(".pt"), manifest, "hash", primary=True)
        self.assertEqual(record["checkpoint_sha256"], exam.sha(path.with_suffix(".pt")))
        settings["limit"] = 12000
        path.write_text(json.dumps(report))
        with self.assertRaises(exam.Locked):
            exam.complete(path.with_suffix(".pt"), manifest, "hash", primary=True)

    def test_baselines_and_boundary_masks(self):
        batches = synthetic()
        x, y, _ = batches[0]
        fitted = exam.Counts([(x.numpy(), y.numpy())], vocab=9)
        self.assertEqual(fitted.tokens, 164)
        self.assertEqual(fitted.pairs[loader.BOS].sum(), 2)
        self.assertEqual(fitted.pairs[loader.EOS].sum(), 0)
        self.assertEqual(fitted.pairs[5, loader.EOS], 2)
        self.assertEqual(fitted.pairs[4, 5], 80)
        p = (80 + .5)/(164 + .5*9)
        u = torch.tensor([loader.BOS, 8])
        v = torch.tensor([4, 4])
        np.testing.assert_allclose(np.exp(-fitted.score(u, v, False)[0]), [p, p])
        np.testing.assert_allclose(np.exp(-fitted.score(u, v, True)[0]), [(1+10*p)/12, p])
        for conditional in (True, False):
            s = exam.score_stage(batches, counts=fitted, conditional=conditional)
            self.assertEqual(s["prose"]["tokens"], 161)
            self.assertEqual(s["exercises"]["tokens"], 3)
            self.assertEqual(s["all"]["tokens"], 164)

    def test_last_exit_agrees_with_training_evaluator(self):
        for kind in exam.KINDS:
            net = ProgressiveLM(kind, 8, 2)
            original = evaluate(net, synthetic(), exits=True)
            result = exam.score_stage(synthetic(), net=net)
            self.assertEqual(result["all"]["accuracy"], original["next_token_accuracy"])
            for name, key in (("all", "ce"), ("prose", "prose_ce"), ("exercises", "exercises_ce")):
                self.assertAlmostEqual(result[name]["ce"], original["layers"][-1][key], delta=2e-6)

    def test_pool_losses_before_exponentiation(self):
        a = dict(tokens=1, nll=4., correct=0)
        b = dict(tokens=9, nll=9., correct=6)
        z = dict(tokens=0, nll=0., correct=0)
        s = exam.summary([dict(prose=a, exercises=z), dict(prose=z, exercises=b)])
        self.assertAlmostEqual(s["all"]["ppl"], math.exp(1.3))
        self.assertAlmostEqual(s["all"]["accuracy"], .6)
        self.assertAlmostEqual(s["exercises"]["ppl"], math.e)

    def test_hash_cache_changes_with_same_length_bytes_or_data(self):
        path = self.root / "weights"
        fn = Mock(return_value={"score": 42})
        for source, raw in [("x", b"aaaa"), ("x", b"aaaa"), ("x", b"aaab"), ("y", b"aaab")]:
            path.write_bytes(raw)
            self.assertEqual(exam.cached(dict(data=source), exam.sha(path), fn), {"score": 42})
        self.assertEqual(fn.call_count, 3)

    def test_synthetic_end_to_end_with_cache(self):
        x, y, _ = synthetic()[0]
        manifest = dict(totals=dict(train=dict(tokens=4*164)),
                        parts={f"test_{stage}": {"tokens": 164} for stage in exam.STAGES})
        (self.root/"manifest.json").write_text(json.dumps(manifest))
        models = [(ProgressiveLM("A", 8, 2), dict(group="demo", model="A", seed=4, checkpoint_sha256="abc"))]
        with patch.object(exam, "unlock", return_value=models), patch.object(exam, "inputs", return_value={}), \
             patch.object(exam, "dataset", side_effect=lambda *_: synthetic()) as dataset, \
             patch.object(loader, "batches", return_value=[(x.numpy(), y.numpy())]), patch("builtins.print"):
            exam.run([])
            raw = json.loads((exam.OUT/"results.json").read_text())
            self.assertEqual(len(raw["results"]), 3)
            self.assertEqual(raw["results"][2]["aggregate"]["all"]["tokens"], 4*164)
            self.assertIn("Test stage 4", (exam.OUT/"README.md").read_text())
            exam.run([])
            self.assertEqual(dataset.call_count, 4)


if __name__ == "__main__":
    unittest.main()
