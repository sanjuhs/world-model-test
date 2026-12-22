"""Checks for the social curriculum's semantic labels and held-out settings."""
import itertools
import json
import random
import unittest

from curriculum import social


class SocialTests(unittest.TestCase):
    def test_split_pools_and_format(self):
        for pool in (social._NAMES, social._PLACES):
            for a, b in itertools.combinations(pool.values(), 2):
                self.assertTrue(set(a).isdisjoint(b))
        for split in ("train", "val", "test"):
            a, b = random.Random(71), random.Random(71)
            for stage in range(1, 5):
                for _ in range(150):
                    row = social.generate(a, stage, split)
                    self.assertEqual(row, social.generate(b, stage, split))
                    self.assertEqual(json.loads(json.dumps(row)), row)
                    self.assertTrue(row["template"].startswith(split + "_"))
                    self.assertTrue(row["question"].endswith("?"))
                    self.assertNotIn(row["answer"][-1], ".,?!")
                    text = " ".join(row[k] for k in ("context", "question", "answer"))
                    self.assertLessEqual(len(text.split()), 65)
                    self.assertNotRegex(text, r"\b(Betty|Sam|sugar)\b")

    def test_contrasts(self):
        rng = random.Random(8)
        for split in ("train", "val", "test"):
            for _ in range(80):
                rows = social.contrast_set(rng, split)
                self.assertEqual(len(rows), 4)
                self.assertEqual(len({r["context"] for r in rows}), 4)
                self.assertEqual(len({r["question"] for r in rows}), 1)
                for field in ("speaker", "listener", "item", "claim", "intended_belief", "quote"):
                    self.assertEqual(len({r["facts"][field] for r in rows}), 1)
                self.assertEqual({r["answer"] for r in rows}, {"truth", "mistake", "lie", "unknown"})
                for r in rows:
                    f = r["facts"]
                    self.assertTrue(r["context"].endswith(f["quote"]))
                    self.assertIn(f["actual"], r["context"].split(".")[0])
                    self.assertEqual(f["intended_belief"], f["claim"])
                    if f["belief"] is None:
                        label = "unknown"
                    elif f["claim"] != f["belief"]:
                        label = "lie"
                    elif f["claim"] != f["actual"]:
                        label = "mistake"
                    else:
                        label = "truth"
                    self.assertEqual(r["answer"], label)

    def test_perception_and_permission(self):
        rng = random.Random(9)
        for _ in range(900):
            row = social.generate(rng, rng.choice([2, 3]), "train")
            f = row["facts"]
            if row["task"] == "belief":
                self.assertEqual(row["answer"], f["end"] if f["seen"] else f["start"])
            if row["task"] == "reality":
                self.assertEqual(row["answer"], f["end"])
            if row["task"] == "permission":
                self.assertNotEqual(f["item"], "badge")
                self.assertEqual(row["answer"], "unknown" if f["badge"] is None else
                                 "yes" if f["badge"] == f["allowed"] else "no")


if __name__ == "__main__":
    unittest.main()
