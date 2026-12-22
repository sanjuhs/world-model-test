"""Synthetic and training-only checks. Never load any actual research checkpoints."""
from __future__ import annotations

import io
from itertools import islice
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from . import three_way as tw


def train_sample(n=12):
    data = tw.data
    nouns = {data.INDEX[x] for x in data.NOUNS}
    return list(islice((r for r in data.training(257, mixed=True) if sum(t in nouns for t in r[0]) == 3), n))


class ThreeWayTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(123)

    def test_matched_amounts_and_ties(self):
        p = torch.tensor([[[.10, .05, .30, .05, .50], [.20, .45, .35, .00, .00]],
                          [[.00, .25, .25, .25, .25], [.50, .25, .25, .00, .00]]])
        slots = torch.tensor([[1, 2, 4], [1, 2, 3]])
        (a, b), meta = tw.redirect(p, slots)
        self.assertEqual(meta["source_position"].tolist(), [2, 1])
        self.assertEqual(meta["a_position"].tolist(), [1, 2])
        self.assertEqual(meta["b_position"].tolist(), [4, 3])
        self.assertEqual(meta["source_tie"].tolist(), [False, True])
        for q in (a, b):
            torch.testing.assert_close(q.sum(-1), p.sum(-1))
            self.assertTrue((q[0, :, 2] == 0).all())
            self.assertTrue(torch.equal(q[:, :, 0], p[:, :, 0]))
        torch.testing.assert_close(a[0, :, 1], p[0, :, 1]+p[0, :, 2])
        torch.testing.assert_close(b[0, :, 4], p[0, :, 4]+p[0, :, 2])
        torch.testing.assert_close((a-p).norm(dim=-1), (b-p).norm(dim=-1))

    def test_different_lengths_and_gold_independence(self):
        rows = train_sample()
        ids, lengths, _ = next(tw.study.pack(rows))
        slots = tw.noun_positions(ids, lengths)
        self.assertTrue((lengths < ids.size(1)).any())
        # Padding that looks like a noun must be ignored.
        padded = ids.clone()
        padded[torch.arange(ids.size(1))[None, :] >= lengths[:, None]] = tw.data.INDEX["ball"]
        self.assertTrue(torch.equal(slots, tw.noun_positions(padded, lengths)))
        other = [(x, next(x[j] for j in pos if x[j] != y)) for (x, y), pos in zip(rows, slots.tolist())]
        for arm in tw.ARMS:
            model = tw.study.build(arm)
            stats, info = tw.evaluate(model, rows)
            _, info_changed = tw.evaluate(model, other)
            self.assertEqual(stats["prompts"], len(rows))
            self.assertEqual(stats["replay_argmax_changes"], 0)
            self.assertLessEqual(stats["max_displacement_error"], tw.TOL)
            for field in info:
                self.assertTrue(torch.equal(info[field], info_changed[field]))
            batch2 = tw.intervene(model, padded, lengths)
            for field in ("prediction_a", "prediction_b", "source", "clean"):
                self.assertTrue(torch.equal(info[field], batch2[field]))
            raw = io.BytesIO()
            tw.write_rows(raw, "training", rows, info)
            self.assertEqual(len(raw.getvalue().splitlines()), len(rows))

    def test_all_failures_and_constant_outputs_remain_in_denominator(self):
        model = tw.study.build("tied_B")
        ids, lengths, _ = next(tw.study.pack(train_sample(6)))
        info = tw.intervene(model, ids, lengths)
        info["clean"] = info["a"]
        info["prediction_a"] = info["prediction_b"] = info["a"]
        s = tw.score(info, info["source"])
        self.assertEqual(s["clean_wrong"]["prompts"], 6)
        self.assertIsNone(s["clean_correct"]["destination"])
        self.assertEqual(s["contrast"], 0)
        self.assertEqual(s["unchanged"], 1)
        info["prediction_b"] = info["b"]
        s = tw.score(info, info["source"])
        self.assertEqual(s["contrast"], 1)
        self.assertEqual(s["both_complete"], 1)
        self.assertEqual(s["correct"], 0)

    def test_random_checkpoint_load_and_report(self):
        # Only local random weights. No query generation on the evaluation partition.
        with tempfile.TemporaryDirectory() as tmp, patch.object(tw.study, "OUT", Path(tmp)):
            originals = {arm: tw.study.build(arm) for arm in tw.ARMS}
            for arm, regime, seed in tw.COHORT:
                net = originals[arm]
                stem = Path(tmp)/f"{arm}_{regime}_{seed}"
                pt = stem.with_suffix(".pt")
                torch.save(net.state_dict(), pt)
                rec = dict(arm=arm, regime=regime, seed=seed, training_input_tokens=2097576,
                           history=[{"step": 1561}], trainable=sum(p.numel() for p in net.parameters()),
                           sources=tw.study.sources(), sha256=tw.study.digest(pt))
                stem.with_suffix(".json").write_text(json.dumps(rec))
            models = tw.unlock()
            self.assertEqual(len(models), 20)
            data = train_sample(6)
            cases = []
            for (arm, regime, seed), (model, _, _) in models.items():
                s, _ = tw.evaluate(model, data)
                cases.append(dict(arm=arm, regime=regime, seed=seed, predictions="mock.gz",
                                  frames={k: s for k in tw.FRAMES}))
            summary = tw.report(cases)
            self.assertEqual(len(summary), 8)
            self.assertIn("median destination advantage", tw.markdown(cases, summary))
            json.dumps(summary, allow_nan=False)

    def test_invalid_cohort_stops_before_prompt_access(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(tw.study, "OUT", Path(tmp)), \
             patch.object(tw.data, "heldout") as heldout:
            with self.assertRaisesRegex(ValueError, "Incomplete cohort"):
                tw.run()
            for a, r, s in tw.COHORT:
                stem = Path(tmp)/f"{a}_{r}_{s}"
                stem.with_suffix(".pt").write_bytes(b"invalid")
                rec = dict(arm=a, regime=r, seed=s, training_input_tokens=2097576, history=[{"step": 1561}],
                           sources=tw.study.sources(), sha256="incorrect")
                stem.with_suffix(".json").write_text(json.dumps(rec))
            with self.assertRaisesRegex(ValueError, "hash failure"):
                tw.run()
            heldout.assert_not_called()


if __name__ == "__main__":
    unittest.main()
