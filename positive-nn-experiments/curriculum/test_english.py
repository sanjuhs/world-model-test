"""Regression tests for grammar, figurative meanings and split boundaries."""
import json
import random
import re
import unittest

from curriculum import english


class EnglishTests(unittest.TestCase):
    def test_format_reproducibility_and_coverage(self):
        tasks = ({"article", "plural"}, {"unit", "quantity", "noun_kind"},
                 {"simile", "property", "comparison"}, {"figure", "meaning"})
        for split in english._SPLITS:
            a, b = random.Random(142), random.Random(142)
            for stage, expected in enumerate(tasks, 1):
                seen = set()
                for _ in range(250):
                    row = english.generate(a, stage, split)
                    self.assertEqual(row, english.generate(b, stage, split))
                    self.assertEqual(row, json.loads(json.dumps(row)))
                    self.assertTrue(row["template"].startswith(split + "_"))
                    self.assertTrue(row["question"].endswith("?"))
                    self.assertNotIn(row["answer"][-1], ".?!")
                    text = " ".join(row[k] for k in ("context", "question", "answer"))
                    self.assertLessEqual(len(text.split()), 60)
                    self.assertNotRegex(text, r"(?i)\b(Betty|Sam|sugar)\b")
                    seen.add(row["task"])
                self.assertEqual(seen, {"eng_" + t for t in expected})
        for stage, split in ((0, "train"), (5, "val"), (2, "other")):
            with self.assertRaises(ValueError):
                english.generate(a, stage, split)

    def test_diversity_and_split_boundaries(self):
        rng = random.Random(321)
        held_out = set()
        for split in english._SPLITS:
            lines = {line for row in english._FIGURES[split] for line in row[:3]}
            self.assertTrue(lines.isdisjoint(held_out))
            held_out.update(lines)
            for stage in range(1, 5):
                prompts = set()
                for _ in range(5500):
                    row = english.generate(rng, stage, split)
                    prompts.add((row["context"], row["question"]))
                self.assertGreaterEqual(len(prompts), 5000)

    def test_articles_and_plurals(self):
        for word in ("uniform", "unicorn", "red apple", "small egg"):
            self.assertEqual(english._article(word), "a")
        for word in ("apple", "umbrella", "hourglass", "old coat", "enormous unicorn"):
            self.assertEqual(english._article(word), "an")
        examples = dict(child="children", leaf="leaves", apple="apples", goose="geese",
                        key="keys", box="boxes", cherry="cherries", sheep="sheep")
        for k, v in examples.items():
            self.assertEqual(english._PLURALS[k], v)
        rng = random.Random(4)
        colors = set()
        for _ in range(3600):
            row = english.generate(rng, 1, "train")
            self.assertEqual(row["context"].count("___"), 1)
            if row["task"] == "eng_article":
                word = re.search(r"___ (\w+)", row["context"])[1]
                vowel = word[0] in "aeio" or word in ("umbrella", "hourglass")
                self.assertEqual(row["answer"], "an" if vowel else "a")
                if row["facts"]["noun"] == "apple":
                    colors.add(word)
            else:
                noun = re.search(r'"(\w+)"', row["question"])[1]
                self.assertEqual(english._PLURALS[noun], row["answer"])
        self.assertTrue({"red", "green", "yellow"} <= colors)

    def test_units_and_amounts(self):
        rng = random.Random(17)
        targets = set()
        for split in english._SPLITS:
            for _ in range(500):
                row = english.generate(rng, 2, split)
                noun = re.search(r"\b(\w+) of (\w+)", row["context"])
                unit, mass = noun.groups()
                if row["task"] == "eng_quantity":
                    target = re.search(r"How ___ (\w+)", row["context"])[1]
                    targets.add(target)
                    self.assertEqual(row["answer"], "much" if target == mass else "many")
                elif row["task"] == "eng_unit":
                    self.assertEqual(row["answer"], unit)
                    self.assertIn(unit, row["question"])
                else:
                    target = re.search(r'"(\w+)"', row["question"])[1]
                    self.assertEqual(row["answer"], "mass noun" if target == mass else "count noun")
        self.assertTrue({"apples", "rice", "cups"} <= targets)

    def test_figures_and_speakers(self):
        rng = random.Random(79)
        for i, split in enumerate(english._SPLITS):
            similes = {r[0][i]: r for r in english._SIMILES}
            kinds = {}
            for literal, metaphor, hyperbole, idea, amount in english._FIGURES[split]:
                kinds[literal] = ("literal description", None)
                kinds[metaphor] = ("metaphor", idea)
                kinds[hyperbole] = ("hyperbole", amount)
            for stage in (3, 4):
                positions = set()
                for _ in range(450):
                    row = english.generate(rng, stage, split)
                    lines = re.findall(r'(\w+) said, "([^.]+)\."', row["context"])
                    self.assertEqual(len(lines), 2)
                    f = row["facts"]
                    positions.add(lines.index((f["speaker"], f["line"])))
                    line = dict(lines)[f["speaker"]]
                    q = row["question"]
                    self.assertTrue(f["speaker"] in q or f.get("subject", "missing") in q)
                    if stage == 4:
                        label, meaning = kinds[line]
                        expected = label if row["task"] == "eng_figure" else meaning
                        self.assertIn(expected, q)
                    else:
                        _, plain, comparison, prop, _, image = similes[f["subject"]]
                        is_plain = line.endswith(plain)
                        self.assertTrue(is_plain or line.endswith(comparison))
                        if row["task"] == "eng_simile":
                            expected = "literal description" if is_plain else "simile"
                        else:
                            self.assertFalse(is_plain)
                            expected = prop if row["task"] == "eng_property" else image
                    self.assertEqual(row["answer"], expected)
                self.assertEqual(positions, {0, 1})
