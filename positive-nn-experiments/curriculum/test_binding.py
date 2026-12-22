"""Guards for the controlled two-owner word-level dataset."""
import itertools
import unittest
from collections import Counter

from curriculum import binding


class TestBinding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = binding.make_data()

    def test_reproducible(self):
        self.assertEqual(self.data, binding.make_data())
        self.assertEqual(len(self.data["vocab"]), 50)
        self.assertEqual(len(set(self.data["vocab"])), 50)

    def test_alignment_and_answers(self):
        seen, groups = set(), set()
        for split, size in (("train", 20000), ("val", 2000), ("test", 2000)):
            rows = self.data[split]
            self.assertEqual(len(rows), size)
            for a, b in zip(rows[0::2], rows[1::2]):
                self.assertNotIn(a["group"], groups)
                groups.add(a["group"])
                self.assertEqual(a["group"], b["group"])
                self.assertEqual((a["answer"], a["other"]), (b["other"], b["answer"]))
                self.assertEqual([i for i, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y],
                                 [0, 5])
                for r in (a, b):
                    self.assertEqual(set(r), {"ids", "answer", "other", "group"})
                    ids = r["ids"]
                    self.assertEqual(len(ids), 14)
                    self.assertNotIn(tuple(ids), seen)
                    seen.add(tuple(ids))
                    self.assertEqual(binding.encode(binding.decode(ids)), ids)
                    self.assertNotEqual(ids[0], ids[5])
                    self.assertNotEqual(ids[3], ids[8])
                    ownership = {ids[0]: ids[3], ids[5]: ids[8]}
                    self.assertEqual(r["answer"], ownership[ids[-1]])
                    self.assertEqual(set(ownership.values()), {r["answer"], r["other"]})

    def test_coverage_and_balance(self):
        held = set()
        for split, size in (("train", 250), ("val", 25), ("test", 25)):
            rows = self.data[split]
            pairs = {tuple(sorted((r["answer"], r["other"]))) for r in rows}
            self.assertEqual(len(pairs), size)
            self.assertTrue(held.isdisjoint(pairs))
            held |= pairs
            self.assertEqual({i for r in rows for i in r["ids"]}, set(range(50)))
            for col in (0, 5, 13, 3, 8):
                self.assertEqual(len(set(Counter(r["ids"][col] for r in rows).values())), 1)
            # Every person gives every noun equally often as the answer.
            bindings = Counter((r["ids"][-1], r["answer"]) for r in rows)
            self.assertEqual(len(bindings), len(binding.NAMES) * len(binding.NOUNS))
            self.assertEqual(len(set(bindings.values())), 1)
            for parity in (0, 1):
                self.assertEqual(sum(r["answer"] == r["ids"][3] for r in rows[parity::2]),
                                 len(rows) // 4)
        self.assertEqual(held, set(itertools.combinations(range(20, 45), 2)))


if __name__ == "__main__":
    unittest.main()
