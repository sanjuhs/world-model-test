"""Verify the copy curriculum, schedule, and saved models if present."""
import json
import unittest

import torch

from positive_lab import b_curriculum as study


class CurriculumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.raw = study.make_data()

    def test_copy_keeps_exactly_the_requested_clause(self):
        ids, target, other = study.tensors(self.raw["train"])
        easy = study.single_owner(ids)
        self.assertEqual(easy.shape, (len(ids), 9))
        self.assertTrue(torch.equal(easy[:, 0], ids[:, -1]))
        self.assertTrue(torch.equal(easy[:, 3], target))
        self.assertTrue(torch.equal(easy[:, 5:], ids[:, 10:]))
        self.assertFalse((easy == other[:, None]).any())
        self.assertEqual((easy[:, 3] == ids[:, 3]).sum().item(), len(ids)//2)

    def test_matched_training_pairs_and_budget(self):
        forbidden = {tuple(sorted((r["ids"][3], r["ids"][8])))
                     for split in ("val", "test") for r in self.raw[split]}
        fingerprints = set()
        for seed in study.SEEDS:
            batches, fingerprint = study.matched_batches(self.raw["train"], seed)
            fingerprints.add(fingerprint)
            self.assertEqual(len(batches), 600)
            self.assertEqual(sum(x.numel() for x, _ in batches), 499200)
            self.assertEqual(sum(y.numel() for _, y in batches), 38400)
            self.assertTrue(all(x.shape == (64, 9) for x, _ in batches[:120]))
            ids = torch.stack([x for x, _ in batches[120:]])
            answers = torch.stack([y for _, y in batches[120:]])
            self.assertEqual(ids.shape, (480, 64, 14))
            self.assertTrue(torch.equal(ids[:, ::2, 0], ids[:, 1::2, 5]))
            self.assertTrue(torch.equal(ids[:, ::2, 5], ids[:, 1::2, 0]))
            for col in (3, 8, 13):
                self.assertTrue(torch.equal(ids[:, ::2, col], ids[:, 1::2, col]))
            self.assertTrue(((answers == ids[:, :, 3]).sum(1) == 32).all())
            self.assertTrue(((answers == ids[:, :, 8]).sum(1) == 32).all())
            pairs = {tuple(sorted(pair)) for pair in ids[:, ::2, [3, 8]].reshape(-1, 2).tolist()}
            self.assertTrue(pairs.isdisjoint(forbidden))
        self.assertEqual(len(fingerprints), len(study.SEEDS))

    def test_only_lesson_order_changes(self):
        for seed in study.SEEDS:
            fixed = study.order(seed, "ordered")
            mixed = study.order(seed, "shuffled")
            self.assertEqual(fixed, list(range(600)))
            self.assertEqual(sorted(mixed), fixed)
            self.assertEqual(mixed[-100:], fixed[-100:])
            self.assertEqual([x for x in mixed if x < 120], fixed[:120])
            self.assertEqual([x for x in mixed if x >= 120], fixed[120:])
            self.assertNotEqual(mixed, fixed)
            self.assertEqual(mixed, study.order(seed, "shuffled"))

    def test_written_protocol_and_untouched_B(self):
        self.assertEqual(study.digest(study.OUT / "PROTOCOL.md"), study.PROTOCOL)
        ids = study.tensors(self.raw["train"])[0][:4]
        net = study.Tiny("B", len(study.VOCAB))
        _, traces = net(ids)
        for layer, (activity, _, _, _, _, drive) in zip(net.layers, traces):
            sq = drive.square().reshape(4, 14, -1, 8)
            expected = sq / (.5 + sq.sum(-1, keepdim=True))
            torch.testing.assert_close(expected.reshape_as(activity), activity)
            self.assertFalse(layer.calibrated)

    @unittest.skipUnless((study.OUT / "summary.json").exists(), "Run the optional study first")
    def test_replay_all_saved_scores(self):
        report = json.loads((study.OUT / "summary.json").read_text())
        self.assertEqual(report["summary"], study.summary(report["records"]))
        self.assertEqual(len(report["records"]), 20)
        original = study.tensors(self.raw["test"])
        group = study.make_groups(self.raw["test"])
        for seed in study.SEEDS:
            _, fingerprint = study.matched_batches(self.raw["train"], seed)
            for entry in report["records"]:
                if entry["seed"] != seed:
                    continue
                name = f"{entry['kind']}_{seed}_{entry['arm']}"
                saved = json.loads((study.OUT / (name + ".json")).read_text())
                self.assertEqual(saved["schedule"], study.order(seed, entry["arm"]))
                self.assertEqual(entry["batches_sha256"], fingerprint)
                path = study.OUT / (name + ".pt")
                self.assertEqual(study.digest(path), entry["checkpoint_sha256"])
                checkpoint = torch.load(path, weights_only=True, map_location="cpu")
                net = study.Tiny(entry["kind"], len(study.VOCAB)).eval()
                net.load_state_dict(checkpoint["state_dict"], strict=True)
                if net.kind == "B":
                    self.assertTrue(all(not layer.calibrated for layer in net.layers))
                    self.assertTrue(all(p.min() >= 0 for p in net.parameters()))
                pred = study.predict(net, original[0])
                correct = pred == original[1]
                pairs = study.rate(correct.reshape(-1, 2).all(1))
                self.assertAlmostEqual(pairs, entry["primary"]["pair"], places=6)
                self.assertEqual(entry["primary"]["strong"], pairs >= .90 and study.rate(correct) >= .95)
                for q in study.FRAMES:
                    ids = study.reframe(group["original"], q)
                    correct = study.predict(net, ids) == group["target"]
                    self.assertEqual(study.rate(correct.reshape(-1, 4).all(1)),
                                     entry["stress"][q]["all_four"])


if __name__ == "__main__":
    unittest.main()
