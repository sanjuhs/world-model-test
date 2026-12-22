"""Fast deterministic checks. No optimizer, checkpoint reads or training."""
import unittest

import torch

from curriculum.binding import make_data, decode
from positive_lab import distance as d


class DistanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.raw = make_data()

    def test_only_frames_change(self):
        test = d.make_groups(self.raw["test"])
        inputs = test["original"]
        for frame, words in d.FRAMES.items():
            ids = d.reframe(inputs, frame)
            self.assertEqual(ids.shape[1], 11 + len(words.split()))
            self.assertLessEqual(ids.shape[1], 14)
            self.assertTrue(torch.equal(ids[:, :10], inputs[:, :10]))
            self.assertTrue(torch.equal(ids[:, -1], inputs[:, -1]))
            self.assertEqual(decode(ids[0, 10:-1].tolist()), words)
            labels = torch.where(ids[:, 0] == ids[:, -1], ids[:, 3], ids[:, 8])
            self.assertTrue(torch.equal(labels, test["target"]))
        self.assertTrue(torch.equal(inputs, d.reframe(inputs, "original")))
        self.assertTrue(torch.equal(test["short"], d.reframe(inputs, "short")))

    def test_unseen_wordings_and_lengths(self):
        old = {d.FRAMES[f] for f in d.TRAIN}
        self.assertEqual(old, {"Item kept by", "kept by"})
        lengths = {len(s.split()) for s in old}
        for q in ("short", "new_14", "new_12", "name_only"):
            self.assertNotIn(d.FRAMES[q], old)
            self.assertEqual(len(d.FRAMES[q].split()) in lengths, q in ("short", "new_14"))
        pair_splits = [{tuple(sorted((r["ids"][3], r["ids"][8]))) for r in self.raw[s]}
                       for s in ("train", "val", "test")]
        self.assertEqual(len(set.union(*pair_splits)), sum(map(len, pair_splits)))

    def test_schedule_balance_and_counterfactual_match(self):
        for seed in d.SEEDS:
            varied = d.schedule(seed, "varied")
            self.assertEqual(varied, d.schedule(seed, "varied"))
            self.assertEqual(d.schedule(seed, "fixed"), ["original"] * d.STEPS)
            self.assertEqual([varied.count(q) for q in d.TRAIN], [300, 300])
        self.assertNotEqual(d.schedule(17, "varied"), d.schedule(29, "varied"))

    def test_calibration_does_not_see_later_tokens(self):
        torch.manual_seed(55)
        net = d.Tiny("C", len(d.VOCAB), dim=8).eval()
        rows = torch.tensor([r["ids"] for r in self.raw["train"][:8]])
        changed = rows.clone()
        changed[:, 9:] = rows.flip(0)[:, 9:]
        with torch.no_grad():
            _, traces = net(rows)
            self.assertTrue(all(not block.calibrated for block in net.layers))
            d.calibrate_next(net, traces)
            prior = [trace[-1].mean((0, 1)) for trace in traces]
            orig, _ = net(rows, all_tokens=True)
            edited, _ = net(changed, all_tokens=True)
            single, _ = net(rows[:1], all_tokens=True)
            for index, layer in enumerate(net.layers):
                torch.testing.assert_close(layer.threshold, prior[index])
                torch.testing.assert_close(orig[index][:, :9], edited[index][:, :9])
                torch.testing.assert_close(orig[index][:1], single[index], atol=5e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
