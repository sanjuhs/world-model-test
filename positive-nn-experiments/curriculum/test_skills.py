"""Regression checks for held-out combinations and labels in short skill stories."""
import json
import random
import re
import unittest

from curriculum import skills


class SkillsTests(unittest.TestCase):
    def test_no_shared_operands(self):
        owners = {}
        for split, bank in skills._BANK.items():
            for op, examples in bank.items():
                self.assertTrue(examples)
                for x, y, *tail in examples:
                    pairs = [(x, y)]
                    if tail:
                        subtotal = x + y if op == "+-" else x - y
                        pairs.append((subtotal, tail[0]))
                    for a, b in pairs:
                        self.assertEqual(owners.setdefault(tuple(sorted((a, b))), split), split)

    def test_solutions_and_format(self):
        a, b = random.Random(314), random.Random(314)
        for split in ("train", "val", "test"):
            for stage in range(1, 5):
                seen = set()
                for _ in range(300):
                    row = skills.generate(a, stage, split)
                    self.assertEqual(row, skills.generate(b, stage, split))
                    seen.add(row["task"])
                    self.assertEqual(json.loads(json.dumps(row)), row)
                    self.assertTrue(row["template"].startswith(split + "_"))
                    self.assertTrue(row["question"].endswith("?"))
                    self.assertNotIn(row["answer"][-1], ".!?")
                    text = " ".join(row[k] for k in ("context", "question", "answer"))
                    self.assertLessEqual(len(text.split()), 60)
                    self.assertNotRegex(text, r"(?i)\b(Betty|Sam|sugar)\b")
                    self.assertEqual(row["answer"], str(self.solve(row)), row)
                self.assertEqual(seen, {task for task, _ in skills._TASKS[stage]})

    def solve(self, row):
        task, f, c, q = (row[k] for k in ("task", "facts", "context", "question"))
        if task in ("addition", "subtraction", "multistep_arithmetic"):
            # Read event signs and amounts back from the prose, independently of metadata.
            total = int(re.search(r"\d+", c).group())
            events = re.findall(r"(gets|gives away) (\d+)", c)
            self.assertEqual(len(events), 2 if task == "multistep_arithmetic" else 1)
            for action, quantity in events:
                total += int(quantity) if action == "gets" else -int(quantity)
                self.assertGreaterEqual(total, 0)
            return total
        if task in ("comparison", "multiplication"):
            x, y = map(int, re.findall(r"\d+", c))
            if task == "multiplication":
                return x * y
            return f["name"] if (x > y) == ("more" in q) else f["other"]
        if task == "counting":
            return re.findall(r"\w+", c).count(f["item"])
        if task in ("letter", "spelling"):
            word = c.split("'")[1]
            return " ".join(word) if task == "spelling" else word[0 if "first" in q else -1]
        if task in ("number_order", "alphabet"):
            offset = -1 if "before" in q or "step back" in c else 1
            if task == "alphabet":
                return chr(ord(f["anchor"]) + offset)
            return int(f["anchor"]) + offset
        if task in ("place_change", "object_location"):
            state = f["start"].copy()
            state.update(f["moves"])
            return state[f["target"]]
        if task == "directions":
            compass = ["north", "west", "south", "east"]
            return compass[(compass.index(f["start"]) + (1 if "left" in c else -1)) % 4]
        if task == "reasoning":
            taller, shorter = set(), set()
            for x, relation, y in re.findall(r"(\w+) is (shorter|taller) than (\w+)", c):
                high, low = (x, y) if relation == "taller" else (y, x)
                taller.add(high)
                shorter.add(low)
            winner, = (taller - shorter) if "tallest" in q else (shorter - taller)
            return winner
        self.fail(task)
