"""Validate the four-prompt layout transfer benchmark."""
import unittest
from collections import Counter

from curriculum import binding, flex


def decode_scene(row):
    words = binding.decode(row["ids"]).split()
    facts = []
    for start in (0, 5):
        p, q, r, s, _ = words[start:start+5]
        if (q, r) == ("kept", "the"):
            facts.append((p, s, "A"))
        elif (q, r) == ("kept", "by"):
            facts.append((s, p, "P"))
        else:
            raise ValueError(words)
    return facts


class TestFlex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = flex.make_data()

    def test_layout_and_split(self):
        self.assertEqual(self.data, flex.make_data())
        self.assertEqual(self.data["vocab"], binding.VOCAB)
        seen = set()
        for split in ("train", "val", "test", "stress"):
            rows = self.data[split]
            self.assertEqual(len(rows), 24000 if split == "train" else 2000)
            allowed = ("AP", "PA") if split == "stress" else ("AA", "PP")
            self.assertEqual(Counter(row["layout"] for row in rows),
                             {code: len(rows)//2 for code in allowed})
            original = "test" if split == "stress" else split
            combos = {frozenset((x, y)) for s, x, y in binding._pairs() if s == original}
            present = set()
            for r in rows:
                ids = r["ids"]
                self.assertNotIn(tuple(ids), seen)
                seen.add(tuple(ids))
                self.assertEqual(len(ids), 14)
                self.assertEqual(binding.decode(ids[10:13]), "Item kept by")
                scene = decode_scene(r)
                self.assertEqual(r["layout"], "".join(s[2] for s in scene))
                self.assertNotEqual(scene[0][0], scene[1][0])
                things = {name: noun for name, noun, _ in scene}
                self.assertEqual(things[binding.VOCAB[ids[-1]]], binding.VOCAB[r["answer"]])
                self.assertEqual(set(things.values()), {binding.VOCAB[r["answer"]], binding.VOCAB[r["other"]]})
                present.add(frozenset(things.values()))
            self.assertEqual(present, combos)

    def test_four_queries(self):
        seen = set()
        for split in ("train", "val", "test", "stress"):
            rows = self.data[split]
            for start in range(0, len(rows), 4):
                a, b, c, d = rows[start:start+4]
                self.assertEqual({r["group"] for r in (a, b, c, d)}, {a["group"]})
                self.assertNotIn(a["group"], seen)
                seen.add(a["group"])
                for left, right in ((a, b), (c, d)):
                    self.assertEqual(left["ids"][:-1], right["ids"][:-1])
                    self.assertNotEqual(left["ids"][-1], right["ids"][-1])
                    self.assertEqual((left["answer"], left["other"]), (right["other"], right["answer"]))
                for left, right in ((a, c), (b, d)):
                    self.assertEqual(left["ids"][5:10]+left["ids"][:5]+left["ids"][10:], right["ids"])
                    self.assertEqual(left["answer"], right["answer"])

    def test_matched_stress(self):
        for row, stress in zip(self.data["test"], self.data["stress"]):
            self.assertEqual(row["ids"][10:], stress["ids"][10:])
            self.assertEqual(row["answer"], stress["answer"])
            self.assertEqual(row["other"], stress["other"])
            self.assertEqual(sum(x != y for x, y in zip(row["layout"], stress["layout"])), 1)
            self.assertEqual([s[:2] for s in decode_scene(row)], [s[:2] for s in decode_scene(stress)])


if __name__ == "__main__":
    unittest.main()
