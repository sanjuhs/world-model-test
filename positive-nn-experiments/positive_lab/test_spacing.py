"""Offline controls for the spacing intervention. No checkpoint writes."""
import unittest

import torch
from torch.nn import functional as F

from positive_lab import spacing as s


class SpacingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        raw = s.d.make_data()["train"][:16]
        cls.ids = torch.tensor([r["ids"] for r in raw])
        cls.y = torch.tensor([r["answer"] for r in raw])

    def test_same_initial_state_except_distance_ids(self):
        for kind in s.d.KINDS:
            original = s.make_net(kind, 17, "reference")
            for arm in ("no_second", "far_tied"):
                edited = s.make_net(kind, 17, arm)
                for k, v in original.state_dict().items():
                    if arm == "far_tied" and k == "layers.0.distance":
                        v = v.clamp(max=4)
                    self.assertTrue(torch.equal(v, edited.state_dict()[k]), k)
                self.assertTrue(edited.layers[0].bias.requires_grad)
                self.assertFalse(edited.layers[1].bias.requires_grad)
                self.assertTrue(original.layers[1].bias.requires_grad)
                self.assertFalse(edited.training)

    def test_distance_gradient_removal_leaves_content_gradients(self):
        for kind in s.d.KINDS:
            model = s.make_net(kind, 29, "no_second")
            opt = torch.optim.AdamW(model.parameters(), lr=s.d.LR, weight_decay=.001)
            logits, traces = model(self.ids)
            F.cross_entropy(logits[-1], self.y).backward()
            first, second = model.layers
            self.assertIsNone(second.bias.grad)
            self.assertGreater(first.bias.grad.abs().sum(), 0)
            self.assertGreater(second.q.grad.abs().sum(), 0)
            self.assertFalse(first.calibrated)
            opt.step()
            model.project()
            s.d.calibrate_next(model, traces)
            self.assertTrue((second.bias == 1).all())
            self.assertTrue((first.bias != 1).any())
            self.assertEqual(bool(first.calibrated), kind == "C")

    def test_flat_bias_preserves_scores_under_distance_permutation(self):
        for kind in s.d.KINDS:
            model = s.make_net(kind, 41, "no_second")
            with torch.no_grad():
                reference = model(self.ids)[0][-1]
                model.layers[1].distance.zero_()
                self.assertTrue(torch.equal(reference, model(self.ids)[0][-1]))

    def test_shared_bucket_receives_gradient_and_preserves_short_offsets(self):
        model = s.make_net("C", 53, "far_tied")
        first = model.layers[0]
        self.assertTrue(torch.equal(first.distance[-1, -5:], torch.tensor([4, 3, 2, 1, 0])))
        self.assertTrue((first.distance[-1, :-4] == 4).all())
        F.cross_entropy(model(self.ids)[0][-1], self.y).backward()
        self.assertGreater(first.bias.grad[:, 4].abs().sum(), 0)
        self.assertTrue((first.bias.grad[:, 5:] == 0).all())

    def test_paired_frames_and_only_final_name_is_queried(self):
        for seed in s.d.SEEDS:
            schedule = s.d.schedule(seed, "varied")
            self.assertEqual(schedule.count("original"), 300)
            self.assertEqual(schedule.count("alt_train"), 300)
            self.assertTrue(set(schedule).isdisjoint({"short", "new_14", "new_12", "name_only"}))
        for q in s.d.FRAMES:
            inputs = s.d.reframe(self.ids, q)
            self.assertTrue(torch.equal(inputs[:, -1], self.ids[:, -1]))
            self.assertTrue(torch.equal(inputs[:, :10], self.ids[:, :10]))
            self.assertTrue(torch.equal(torch.where(inputs[:, -1] == inputs[:, 0],
                                                     inputs[:, 3], inputs[:, 8]), self.y))


if __name__ == "__main__":
    unittest.main()
