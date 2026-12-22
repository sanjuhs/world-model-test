"""No optimization. Test the pairing, split, and, when present, frozen prediction archives."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import init_control as c


class InitControlTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_identical_initializations_and_rule(self):
        for init in c.INITS:
            start = c.initialize(401, init)
            a, b = [c.paired(start, rule) for rule in c.RULES]
            self.assertEqual(c.fingerprint(a), c.fingerprint(b))
            self.assertEqual(c.fingerprint(a), c.fingerprint(c.initialize(401, init)))
            self.assertNotEqual(a.key.data_ptr(), b.key.data_ptr())
            self.assertTrue(a.positive and not b.positive)
            self.assertEqual(c.weight_info(b)["negative"], 0)
            with torch.no_grad():
                for model in (a,b):
                    model.key[0, 0] = -0.3
                    model.strength[0] = -3.
                    model.priority[0] = 9.
                    model.project()
            self.assertEqual(c.weight_info(a)["negative"], 0)
            self.assertEqual(c.weight_info(b)["negative"], 1)
            self.assertTrue(torch.equal(a.strength, b.strength) and torch.equal(a.priority,b.priority))

    def test_original_sparse_and_fresh_dense(self):
        for seed in c.SEEDS:
            a, b = c.initialize(seed, "sparse"), c.initialize(seed, "dense")
            self.assertEqual(c.fingerprint(a), c.fingerprint(c.s.create("positive_sentence",seed)))
            self.assertNotEqual(c.fingerprint(a), c.fingerprint(b))
            self.assertGreater(float((a.value < .001).float().mean()), .70)
            self.assertLess(float((b.value < .001).float().mean()), .05)

    def test_partition_and_incomplete_gate(self):
        old = {p for src in (c.s.d, c.s.d.base) for p,k in src.pairs().items() if k!="train"}
        before = c.s.d.PAIR_SEED
        with patch.object(c.s.d,"PAIR_SEED",c.RING):
            rules = c.check_ring(old)
            self.assertEqual(len(rules), 300)
            with TemporaryDirectory() as folder, patch.object(c,"OUT",Path(folder)), \
                 patch.object(c.s.d, "cases") as data:
                with self.assertRaisesRegex(ValueError, "Missing checkpoint"):
                    c.score(rules)
                data.assert_not_called()
        self.assertEqual(c.s.d.PAIR_SEED, before)

    def test_clean_floor(self):
        clean = dict(correct=95,prompts=100,scenes=90,n_scenes=100)
        self.assertTrue(c.passes_floor(clean, dict(clean=19,n=20)))
        self.assertFalse(c.passes_floor(clean, dict(clean=18,n=20)))
        self.assertFalse(c.passes_floor(dict(clean,scenes=89),dict(clean=19,n=20)))
        self.assertFalse(c.passes_floor(dict(clean,correct=94),dict(clean=19,n=20)))

    @unittest.skipUnless((c.OUT/"results.json").is_file(), "No completed cohort")
    def test_archive_identity_and_clean_scores(self):
        models = c.unlock()
        self.assertEqual(len(models),20)
        report = json.loads((c.OUT/"results.json").read_text())
        self.assertEqual(len(report["records"]),20)
        for r in report["records"]:
            start,net,meta = models[f"{r['arm']}_{r['seed']}"]
            self.assertEqual(meta["initial_sha256"],c.fingerprint(start))
            self.assertEqual(meta["sha256"],r["checkpoint_sha256"])
            self.assertEqual(c.weight_info(net),r["weights"])
            self.assertEqual(c.s.digest(c.OUT/r["predictions"]),r["predictions_sha256"])
            with np.load(c.OUT/r["predictions"]) as file:
                gold, clean = file["labels"], file["clean"]
            self.assertEqual(len(clean),2700)
            self.assertEqual(int((clean==gold).sum()),r["clean"]["correct"])
            self.assertEqual(int((clean==gold).reshape(450,6).all(1).sum()),r["clean"]["scenes"])

    @unittest.skipUnless((c.OUT/"results.json").is_file(), "No completed cohort")
    def test_archive_conditional_drops_and_repeated_passes(self):
        report = json.loads((c.OUT/"results.json").read_text())
        repeated = {}
        for r in report["records"]:
            with np.load(c.OUT/r["predictions"]) as file:
                gold, clean, edits = file["labels"],file["clean"],file["edits"]
            self.assertEqual(edits.shape,(50,2,2700))
            for i, row in enumerate(r["nouns"]):
                self.assertFalse(set(row["selected"]) & set(row["control"]))
                self.assertEqual(len(set(row["control"])),row["k"])
                y = gold == row["token"]
                def loss(which, mask):
                    return float((clean[mask]==gold[mask]).mean() - (edits[i,which,mask]==gold[mask]).mean())
                a,b,other = loss(0,y),loss(1,y),loss(0,~y)
                self.assertAlmostEqual(row["treatment"]["target"]["drop"],a)
                self.assertAlmostEqual(row["matched"]["target"]["drop"],b)
                self.assertAlmostEqual(row["treatment"]["other"]["drop"],other)
                floor = ((clean==gold).mean()>=.95 and (clean==gold).reshape(450,6).all(1).mean()>=.90
                         and (clean[y]==gold[y]).mean()>=.95)
                ok = a>=.50-1.e-10 and other<=.05+1.e-10 and a-b>=.25-1.e-10 and floor
                self.assertEqual(row["qualified"],ok)
                key = r["arm"],str(row["k"]),row["noun"]
                repeated[key] = repeated.get(key,0)+int(ok)
        for (arm,size,noun),count in repeated.items():
            stats = report["summary"][arm][size]
            self.assertEqual(stats["by_noun"][noun]["qualified"],count)
            self.assertEqual(noun in stats["repeated"]["qualified"],count>=4)


if __name__ == "__main__":
    unittest.main()
