"""Validate ownership, quoted perspective and information updates."""
import random
import unittest
from collections import Counter, defaultdict
from itertools import combinations

from curriculum import speakers


class SpeakerTests(unittest.TestCase):
    def test_format_and_order(self):
        for a, b in combinations(speakers._NAMES.values(), 2):
            self.assertTrue(set(a).isdisjoint(b))
        r = random.Random(7362)
        counts = defaultdict(Counter)
        for split in speakers._NAMES:
            for stage in range(1, 5):
                for _ in range(650):
                    row = speakers.generate(r, stage, split)
                    f = row["facts"]
                    self.assertIn(f["target_index"], (0, 1))
                    self.assertEqual(len(set(f["speakers"])), 2)
                    self.assertLessEqual(len(" ".join(row[k] for k in
                        ("question", "context", "answer")).split()), 60)
                    self.assertTrue(row["question"].endswith("?"))
                    self.assertNotIn(row["answer"][-1], ".,?!")
                    self.assertTrue(row["template"].startswith(split + "_"))
                    self.assertNotRegex(str(row), r"\b(Betty|Sam|sugar)\b")
                    counts[row["task"]][f["target_index"]] += 1
        self.assertEqual(len(counts), 8)
        for task, freq in counts.items():
            self.assertTrue(.4 < freq[0] / sum(freq.values()) < .6, task)

    def test_reference(self):
        r = random.Random(385)
        for _ in range(1500):
            row = speakers.generate(r, r.randint(1, 4), "train")
            f = row["facts"]
            q, ans, task = row["question"], row["answer"], row["task"]
            a, b = f["speakers"]
            person = f["speakers"][f["target_index"]]
            if task == "pronoun_referent":
                self.assertIn(f["pronoun"], row["context"].split('"')[1].split())
                self.assertEqual(ans, a if f["pronoun"] in ("I", "my") else b)
            elif task == "turn_roles":
                for thing, owner in f["owners"].items():
                    self.assertNotEqual(f["carriers"][thing], owner)
                mapping = f["owners" if f["role"] == "owner" else "carriers"]
                self.assertTrue(any((thing in q and ans == name) or
                                    (name in q and ans == thing)
                                    for thing, name in mapping.items()))
            elif task == "viewpoint_rewrite":
                x, y = f["items"]
                first, second = (x, y) if q.startswith(f"As {a} ") else (y, x)
                self.assertEqual(ans, f"I want the {first} and you want the {second}")
            elif task == "revised_want":
                changed = f["changed_index"]
                self.assertNotIn(f["latest"][changed], f["initial"])
                self.assertEqual(f["latest"][1-changed], f["initial"][1-changed])
                self.assertEqual(ans, f["initial" if "at first" in q else "latest"][f["target_index"]])
            elif task in ("dialogue_belief", "dialogue_access"):
                absent = f"{person} left." in row["context"]
                if task == "dialogue_belief":
                    self.assertEqual(ans, f["first_color" if absent else "final_color"])
                else:
                    self.assertEqual(ans, "no" if absent else "yes")


if __name__ == "__main__":
    unittest.main()
