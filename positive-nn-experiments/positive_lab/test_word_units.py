"""Unit checks with synthetic inputs, random weights and validation examples only."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from . import word_units as w


class WordUnitTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(8)

    def test_minimum_matching(self):
        energies = [7., 0., 7., 3., 8., 50., 5., 19.]
        for selected in itertools.combinations(range(8), 3):
            control, err = w.match(selected, energies)
            rest = set(range(8))-set(selected)
            cost = lambda p: sum(abs(energies[i]-energies[j]) for i,j in zip(selected,p))
            self.assertTrue(set(control) <= rest and len(set(control)) == 3)
            self.assertEqual(cost(control), min(cost(p) for p in itertools.permutations(rest, 3)))
            self.assertAlmostEqual(err, 2*cost(control)/sum(energies[j] for j in (*selected,*control)))
        self.assertEqual(w.match([0, 1], [0.]*6), ([2, 3], 0.))
        with self.assertRaises(ValueError):
            w.match([0, 1], [1., 2., 3.])

    def test_sign_invariant_ranks_and_ties(self):
        a, b = w.NOUN_IDS[:2]
        x = torch.tensor([[1., -2., -2., 0.], [-5., 0., 0., 1.]])
        y = torch.tensor([a, b])
        chosen = w.rank_masks(x, y, [a,b], [1,2])
        self.assertEqual(chosen, w.rank_masks(-x, y, [a,b], [1,2]))
        self.assertEqual(chosen[1]["selected"], [1, 2])
        self.assertEqual(chosen[2]["selected"], [0])

    def test_exact_cutoffs_and_mistakes(self):
        a = dict(target=dict(clean=3, edited=1, n=4), other=dict(clean=11, edited=10, n=20))
        c = dict(target=dict(clean=3, edited=2, n=4))
        self.assertTrue(w.selective(a, c))
        a["other"]["edited"] = 9
        self.assertFalse(w.selective(a, c))
        a["other"]["edited"] = 10
        c["target"]["edited"] = 1
        self.assertFalse(w.selective(a, c))
        before, after = torch.tensor([1, 2, 2]), torch.tensor([2, 1, 2])
        masks = {"sample": torch.ones(3, dtype=torch.bool)}
        metric = w.outcomes(before, (after,torch.zeros(3),torch.zeros(3)), torch.ones(3), masks)["sample"]
        self.assertEqual((metric["lost"],metric["gained"],metric["drop"]), (1,1,0.))

    def test_normalize_after_edit_and_count_every_row(self):
        read = torch.tensor([[3., 4.], [0., 1.], [5., 0.]])
        weights = torch.eye(2)
        choices = [dict(token=0, selected=[0], control=[1])]
        clean = w.decode(read, weights)
        selected, control = w.edits(read, weights, clean, choices)[0]
        self.assertEqual(selected[0].tolist(), [1,1,0])
        self.assertAlmostEqual(float(selected[1][0]), 9/25)
        self.assertAlmostEqual(float(control[2][0]), 18*(.6-1), places=4)
        self.assertEqual(len(control[0]), len(read))

    def test_gate_precedes_split_access(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(w, "SUMMARY", Path(tmp)/"missing"), \
             patch.object(w.scope.d, "cases") as cases:
            with self.assertRaisesRegex(ValueError, "complete scope"):
                w.run()
            w.SUMMARY.write_text(json.dumps(dict(sources=w.scope.sources(), records=[])))
            with self.assertRaisesRegex(ValueError, "40 distinct"):
                w.run()
            cases.assert_not_called()

    def test_validation_pipeline_with_random_models(self):
        cases = w.scope.d.cases(split="val")["brief3"]
        batches = list(w.scope.prior.pack(cases,128))
        validation = torch.cat([y for _,_,y in batches])
        display = []
        for arm in w.ARMS:
            net = w.scope.create(arm, 17)
            read, logits = w.features(net, batches)
            selections = w.rank_masks(read, validation)
            self.assertEqual(len(selections), 100)
            old = w.scope.assess(net, batches, 3)[0]
            dummy = dict(arm=arm, seed=17, sha256="dummy", scores={"brief3":old})
            result = w.analyze(net, dummy, selections, batches)
            for k in w.SIZES:
                self.assertEqual(result["summary"][str(k)]["pooled"]["matched"]["target"]["n"],2700)
            direct = w.edits(read[:10],net.read,logits[:10],selections[:2],block=1)
            joint = w.edits(read[:10],net.read,logits[:10],selections[:2],block=4)
            for left, right in zip(direct, joint):
                for a, b in zip(left, right):
                    for x, y in zip(a, b):
                        torch.testing.assert_close(x, y)
            display.extend(dict(result, seed=s) for s in w.SEEDS)
        report = dict(records=display, repeatability=w.repetition(display))
        self.assertIn("Every seed",w.markdown(report))
        json.dumps(report,allow_nan=False)


if __name__ == "__main__":
    unittest.main()
