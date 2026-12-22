"""Data-only checks for the matched owner edits."""
from collections import Counter
from dataclasses import fields, FrozenInstanceError
from itertools import permutations
import unittest
from unittest.mock import patch

from . import owner_steering as data
from . import scope_data as d

NAMES = {d.INDEX[w] for w in d.NAMES}
NOUNS = {d.INDEX[w] for w in d.NOUNS}
ACTIONS = {d.encode(v) for family in d.ACTIONS for v in family}


def clauses(x):
    start, out = 0, []
    for i, token in enumerate(x):
        if token == d.INDEX['.']:
            out.append(x[start:i+1])
            start = i+1
    assert start == len(x)-4 and len(out) == 3
    return out


def assignment(x):
    return tuple(sorted((f[0], f[-2]) for f in clauses(x)))


class TestOwnerSteering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = data.cases()
        with patch.object(d, 'PAIR_SEED', 230503):
            cls.rules = {tuple(sorted(d.INDEX[w] for w in p)): split
                         for p, split in d.pairs().items()}
            cls.old = set()
            for split in ('val', 'test'):
                original = d.cases(split)
                for frame in ('brief3', 'swap3'):
                    cls.old.update(assignment(x) for x, _ in original[frame])

    def test_contract(self):
        self.assertEqual(len(self.rows), 500)
        self.assertEqual(self.rows, data.cases())
        self.assertEqual([f.name for f in fields(data.Scene)],
                         'a b query target other absent answer target_a target_b'.split())
        with self.assertRaises(FrozenInstanceError):
            self.rows[0].target = -1

    def test_only_two_names_change(self):
        layouts = [Counter(), Counter()]
        for s in self.rows:
            people = {s.query, s.target, s.other, s.absent}
            self.assertEqual(len(people), 4)
            self.assertTrue(people <= NAMES)
            objects = {s.answer, s.target_a, s.target_b}
            self.assertEqual(len(objects), 3)
            self.assertTrue(objects <= NOUNS)
            qa = d.encode('item handled by') + (s.query,)
            self.assertEqual(s.a[-4:], qa)
            self.assertEqual(s.b[-4:], qa)
            self.assertEqual(tuple({s.target: s.other, s.other: s.target}.get(i, i)
                                   for i in s.a), s.b)
            self.assertEqual(sum(i != j for i, j in zip(s.a, s.b)), 2)
            for arm, (x, t, r) in enumerate(((s.a, s.target_a, s.target_b),
                                            (s.b, s.target_b, s.target_a))):
                self.assertIsInstance(x, tuple)
                self.assertNotIn(s.absent, x)
                cs = clauses(x)
                self.assertGreater(len(set(map(len, cs))), 1)
                for f in cs:
                    self.assertIn(f[1:-3], ACTIONS)
                    self.assertEqual(f[-3], d.INDEX['the'])
                self.assertEqual(dict(assignment(x)), {s.query: s.answer, s.target: t, s.other: r})
                names = [f[0] for f in cs]
                layouts[arm][names.index(s.query), names.index(s.target)] += 1
        for counts in layouts:
            self.assertEqual(set(counts), set(permutations(range(3), 2)))
            self.assertEqual(set(counts.values()), {83, 84})

    def test_partition_and_fresh_assignments(self):
        distinct, held = set(), Counter()
        for s in self.rows:
            pair = tuple(sorted((s.target_a, s.target_b)))
            self.assertEqual(self.rules[pair], 'test')
            for obj in pair:
                self.assertEqual(self.rules[tuple(sorted((obj, s.answer)))], 'train')
            held[pair] += 1
            for x in (s.a, s.b):
                distinct.add(assignment(x))
        self.assertEqual(held, Counter({p: 20 for p, split in self.rules.items() if split == 'test'}))
        self.assertEqual(len(distinct), 1000)
        self.assertTrue(distinct.isdisjoint(self.old))

    def test_role_balance(self):
        for role in ('query', 'target', 'other', 'absent'):
            counts = Counter(getattr(s, role) for s in self.rows)
            self.assertEqual(counts, Counter(dict.fromkeys(NAMES, 25)))
            if role != 'query':
                pairs = Counter((s.query, getattr(s, role)) for s in self.rows)
                self.assertEqual(set(pairs), set(permutations(NAMES, 2)))
                self.assertEqual(set(pairs.values()), {1, 2})
        for role in ('answer', 'target_a', 'target_b'):
            counts = Counter(getattr(s, role) for s in self.rows)
            self.assertEqual(counts, Counter(dict.fromkeys(NOUNS, 20)))
        targets = Counter((s.target_a, s.target_b) for s in self.rows)
        self.assertEqual((len(targets), set(targets.values())), (50, {10}))


if __name__ == '__main__':
    unittest.main()
