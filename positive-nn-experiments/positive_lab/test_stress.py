"""Read-only checks for the frozen-model counterfactual probes."""
import unittest

import torch

from curriculum.binding import INDEX, VOCAB, make_data
from positive_lab.network import Tiny
from positive_lab.stress import gap_distance, make_groups, metrics, predict


class StressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows = make_data()["test"]
        cls.data = make_groups(cls.rows)

    def test_groups_cover_every_source_row(self):
        d = self.data
        org = d["original"].reshape(-1, 4, 14)
        self.assertEqual(len(org), 1892)
        self.assertEqual(len(set(map(tuple, d["original"].tolist()))), 4 * len(org))
        sources = torch.tensor([row["ids"] for row in self.rows])
        self.assertTrue((org[d["source_index"]] == sources[:, None]).all(-1).any(1).all())
        self.assertTrue((org[:, 0, :13] == org[:, 1, :13]).all())
        self.assertTrue((org[:, 2, :13] == org[:, 3, :13]).all())
        self.assertTrue((org[:, :2, :5] == org[:, 2:, 5:10]).all())
        self.assertTrue((org[:, :2, 5:10] == org[:, 2:, :5]).all())
        self.assertTrue((org[:, :2, -1] == org[:, 2:, -1]).all())
        self.assertTrue((org[:, 0, -1] != org[:, 1, -1]).all())

    def test_interventions_hold_the_right_words_fixed(self):
        d = self.data
        x = d["original"]
        self.assertTrue((x[:, 11] == INDEX["kept"]).all())
        self.assertTrue(torch.equal(d["short"], x[:, [*range(11), 12, 13]]))
        self.assertTrue(torch.equal(d["constant_query"][:, :-1], x[:, :-1]))
        self.assertTrue((d["constant_query"][:, -1] == INDEX["Ada"]).all())
        self.assertTrue(((x != d["distractor"]).sum(1) == 1).all())
        test_pairs = {tuple(sorted((r["answer"], r["other"]))) for r in self.rows}
        for condition in ("original", "short", "distractor"):
            ids = d[condition]
            oracle = torch.where(ids[:, 0] == ids[:, -1], ids[:, 3], ids[:, 8])
            self.assertTrue(torch.equal(oracle, d["target"]))
            self.assertEqual({tuple(sorted(pair)) for pair in ids[:, [3, 8]].tolist()}, test_pairs)

    def test_metrics_reject_position_and_constant_shortcuts(self):
        d = self.data
        full = metrics(d["target"], d)
        self.assertEqual(full["all_four"], 1.)
        self.assertEqual(full["all_four_source_weighted"], 1.)
        first = metrics(d["original"][:, 3], d)
        self.assertEqual(first["accuracy"], .5)
        for key in ("all_four", "both_orders", "both_queries", "query_changes_prediction"):
            self.assertEqual(first[key], 0.)
        fixed = metrics(d["target"].view(-1, 2)[:, :1].repeat(1, 2).flatten(), d)
        self.assertEqual(fixed["order_invariant"], 1.)
        self.assertEqual(fixed["all_four"], 0.)

    def test_position_restoration_is_local_and_reversible(self):
        p = torch.arange(14)
        keep = p != 11
        expected = (p[:, None] - p[None, :]).abs()[keep][:, keep]
        self.assertTrue(torch.equal(gap_distance(), expected))
        for kind in ("signed", "A", "B", "C"):
            model = Tiny(kind, len(VOCAB), dim=8).eval()
            buffers = {k: v.clone() for k, v in model.named_buffers()}
            ids = self.data["short"][:8]
            before = predict(model, ids)
            predict(model, ids, restore_gap=True)
            self.assertTrue(torch.equal(before, predict(model, ids)))
            for k, v in model.named_buffers():
                self.assertTrue(torch.equal(buffers[k], v))


if __name__ == "__main__":
    unittest.main()
