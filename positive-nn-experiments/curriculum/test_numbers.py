"""Cross-check arithmetic labels, split ownership, and prompt diversity."""
import json
import random
import re
import unittest
from fractions import Fraction
from itertools import combinations

from curriculum import numbers, skills, stories


class NumberTests(unittest.TestCase):
    def test_examples(self):
        rng = random.Random(206)
        twin = random.Random(206)
        for split in ("train", "val", "test"):
            transcribed = {"word": set(), "numeral": set()}
            for stage, tasks in numbers._TASKS.items():
                seen = set()
                for _ in range(600):
                    r = numbers.generate(rng, stage, split)
                    self.assertEqual(r, numbers.generate(twin, stage, split))
                    self.assertEqual(r, json.loads(json.dumps(r)))
                    self.assertTrue(r["template"].startswith(split + "_num_"))
                    self.assertTrue(r["question"].endswith("?"))
                    text = " ".join(r[k] for k in ("context", "question", "answer"))
                    self.assertIsNone(stories.RESERVED.search(text))
                    self.assertLessEqual(len(text.split()), 60)
                    task = r["task"].removeprefix("num_")
                    seen.add(task)
                    if task in transcribed:
                        transcribed[task].add(r["facts"]["number"])
                    self.assertEqual(r["answer"], str(self.solve(task, r)), r)
                self.assertEqual(seen, set(tasks))
            for covered in transcribed.values():
                self.assertEqual(covered, set(range(21)))

    def solve(self, task, r):
        f = r["facts"]
        text = r["context"] + " " + r["question"]
        values = [int(v) for v in re.findall(r"\d+", text)]
        if task == "word":
            return numbers._WORDS[values[0]]
        if task == "numeral":
            return next(i for i, word in enumerate(numbers._WORDS)
                        if re.search(rf"\b{word}\b", text))
        if task == "order":
            return min(values) if "smaller" in text else max(values)
        if task == "inequality":
            a, b = f["numbers"]
            self.assertEqual(sorted(values), sorted([a, b]))
            return "yes" if (a > b) == ("greater" in text) else "no"
        if task == "build_number":
            return 10 * values[0] + values[1]
        if task in ("place_digit", "place_value"):
            tens = "tens" in text
            digit = str(values[0])[0 if tens else 1]
            return digit + "0" if tens and task == "place_value" else digit
        if task in ("sharing", "division"):
            q, rem = divmod(max(values), min(values))
            self.assertEqual(rem, 0)
            return q
        if task == "pattern":
            a, b, c = f["sequence"]
            self.assertEqual(b - a, c - b)
            self.assertEqual(f["step"], b - a)
            self.assertIn(f"add {b-a}" if b > a else f"subtract {a-b}", text)
            return 2 * c - b
        if task in ("fraction_of", "simplify"):
            n, d = map(int, re.search(r"(\d+)/(\d+)", text).groups())
            answer = Fraction(n, d)
            self.assertTrue(0 < answer < 1)
            if task == "simplify":
                self.assertLess(answer.denominator, d)
                return answer
            answer *= max(values)
            self.assertEqual(answer.denominator, 1)
            return answer
        if task == "unit":
            scale = {"minutes": 60, "seconds": 60, "centimeters": 100,
                     "meters": 1000, "grams": 1000, "milliliters": 1000}
            return values[0] * scale[f["target"]]
        if task == "two_step":
            if "for a game" in text:
                removed, groups, size = values
            else:
                groups, size, removed = values
            return groups * size - removed
        self.fail(task)

    def test_all_pairs_respect_skill_splits(self):
        for split, bank in numbers._BANK.items():
            def check(x, y):
                self.assertEqual(skills._fold(x, y), split)
            for examples in bank.values():
                self.assertTrue(examples)
            for key in ("order", "inequality", "share", "simplify"):
                for a, b in bank[key]:
                    check(a, b)
            for n in bank["place"]:
                check(*divmod(n, 10))
            for a, step in bank["pattern"]:
                for t in range(3):
                    check(a + t * step, abs(step))
            for n, d, total in bank["fraction_of"]:
                check(n, d)
                check(total, d)
                check(total // d, n)
            for n, _, _, scale, _ in bank["unit"]:
                check(n, scale)
            for count, size, changes in bank["two_step"]:
                check(count, size)
                for removed in changes:
                    check(count * size, removed)

    def test_variety(self):
        rng = random.Random(93)
        for stage in numbers._TASKS:
            by_split = []
            for split in numbers._SPLITS:
                prompts = set()
                for _ in range(8000 if split == "train" else 500):
                    r = numbers.generate(rng, stage, split)
                    prompts.add(stories.fingerprint(r["context"] + " " + r["question"]))
                if split == "train":
                    self.assertGreaterEqual(len(prompts), 6000)
                by_split.append(prompts)
            for a, b in combinations(by_split, 2):
                self.assertTrue(a.isdisjoint(b))
