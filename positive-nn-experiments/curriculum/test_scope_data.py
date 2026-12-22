"""Generator-only checks on the full training stream and both new held-out splits."""
from collections import Counter
from itertools import combinations, islice
import unittest

from . import scope_data as s
from . import varied_owners as v


def parse(row):
    """Read model inputs directly, without using the generator's story metadata."""
    x, y = row
    names = [i for i, t in enumerate(x[:-1]) if t < 20]
    nouns = [i for i, t in enumerate(x) if 20 <= t < 45]
    assert isinstance(x, tuple) and len(x) <= s.MAX_LENGTH
    assert len(names) == len(nouns)
    assert len({x[i] for i in names}) == len({x[i] for i in nouns}) == len(names)
    starts = names[1:] + [nouns[-1]+2]
    facts = tuple(x[i:j] for i, j in zip(names, starts))
    for i, j, end in zip(names, nouns, starts):
        assert i < j and end == j+2 and x[j-1] == s.INDEX['the']
        assert x[end-1] in (s.INDEX['.'], s.INDEX['and'])
    query = x[starts[-1]:]
    assert dict((f[0], f[-2]) for f in facts)[query[-1]] == y
    return facts, query


def key(facts):
    return tuple(sorted((f[0], f[-2]) for f in facts))


def noun_pairs(facts):
    return combinations(sorted(s.VOCAB[f[-2]] for f in facts), 2)


class TestScopeData(unittest.TestCase):
    def test_vocab_and_new_split(self):
        self.assertEqual(s.VOCAB, v.VOCAB + ('and',))
        self.assertEqual(len(set(s.VOCAB)), 62)
        rules, old = s.pairs(), v.pairs()
        self.assertEqual(set(rules), set(combinations(sorted(s.NOUNS), 2)))
        self.assertEqual(Counter(rules.values()), dict(train=250, val=25, test=25))
        for split, degree in (('train', 20), ('val', 2), ('test', 2)):
            use = Counter(w for pair, part in rules.items() if part == split for w in pair)
            self.assertEqual(use, Counter(dict.fromkeys(s.NOUNS, degree)))
        self.assertTrue(all(old[p] == 'train' for p, part in rules.items() if part != 'train'))

    def test_entire_training_stream(self):
        rules = s.pairs()
        seen, words, layouts, counts = set(), Counter(), Counter(), Counter()
        frames = {s.encode(v.FRAMES[k]) for k in v.TRAIN_FRAMES}
        for row in s.training(181):
            facts, query = parse(row)
            n = len(facts)
            counts[n] += 1
            self.assertNotIn(key(facts), seen)
            seen.add(key(facts))
            self.assertTrue(all(rules[p] == 'train' for p in noun_pairs(facts)))
            self.assertTrue(all(f[-1] == s.INDEX['.'] for f in facts))
            self.assertIn(query[:-1], frames)
            gaps = tuple(len(f)-2 for f in facts)
            self.assertTrue(set(gaps) <= {3, 4, 5} and len(set(gaps)) > 1)
            role = [f[0] for f in facts].index(query[-1])
            layouts[n, query[:-1], gaps, role] += 1
            words.update(row[0])
        self.assertEqual(counts, {2: 50004, 3: 49896})
        self.assertEqual(len(seen), s.TRAIN_SIZE)
        self.assertEqual(set(words), set(range(62)))
        self.assertEqual(sum(words.values()), 2097576)
        for n, k, reps in ((2, 6, 1389), (3, 24, 231)):
            hist = [count for (size, _, _, _), count in layouts.items() if size == n]
            self.assertEqual(hist, [reps]*(3*k*n))

    def test_all_scenes_and_orders(self):
        rules = s.pairs()
        for split in ('val', 'test'):
            data = s.cases(split)
            self.assertEqual(set(data), set(s.OWNERS))
            for case, rows in data.items():
                n = s.OWNERS[case]
                self.assertEqual(len(rows), 450*2*n)
                frame = {'full3': 'full', 'alternate3': 'alternate'}.get(case, 'brief')
                distinct, reserved = set(), Counter()
                for start in range(0, len(rows), 2*n):
                    group = [parse(r) for r in rows[start:start+2*n]]
                    first, reverse = group[0][0], group[n][0]
                    self.assertEqual(len(first), n)
                    self.assertNotIn(key(first), distinct)
                    distinct.add(key(first))
                    self.assertEqual(tuple(f[:-1] for f in reversed(first)),
                                     tuple(f[:-1] for f in reverse))
                    held = [p for p in noun_pairs(first) if rules[p] != 'train']
                    self.assertEqual(len(held), 1)
                    self.assertEqual(rules[held[0]], split)
                    reserved.update(held)
                    order = [f[0] for f in first]
                    if case == 'swap3':
                        order[:2] = reversed(order[:2])
                    for j, (facts, q) in enumerate(group):
                        self.assertEqual(facts, first if j < n else reverse)
                        self.assertEqual(q, s.encode(v.FRAMES[frame]) + (order[j % n],))
                        self.assertEqual(facts[-1][-1], s.INDEX['.'])
                        gaps = tuple(len(f)-2 for f in facts)
                        if case in ('gap6', 'gap7', 'gap7_alt'):
                            self.assertEqual(gaps, (int(case[3]),)*3)
                        else:
                            self.assertTrue(set(gaps) <= {3, 4, 5} and len(set(gaps)) > 1)
                self.assertEqual(len(distinct), 450)
                self.assertEqual((len(reserved), set(reserved.values())), (25, {18}))

    def test_matched_interventions(self):
        for split in ('val', 'test'):
            data = s.cases(split)
            original, swapped = set(), set()
            for j, row in enumerate(data['brief3']):
                x, y = row
                facts, query = parse(row)
                original.add(key(facts))
                for case in ('full3', 'alternate3'):
                    a, b = parse(data[case][j])
                    self.assertEqual((a, b[-1]), (facts, query[-1]))
                    self.assertEqual(len(b), 6)
                for case in ('gap6', 'gap7', 'gap7_alt'):
                    a, b = parse(data[case][j])
                    self.assertEqual((key(a), b), (key(facts), query))
                short = data['gap6'][j][0]
                long = data['gap7'][j][0]
                self.assertEqual(tuple(t for t in long if t != s.INDEX['gently']), short)
                joined, answer = data['joined3'][j]
                self.assertEqual((len(joined), answer), (len(x), y))
                changes = [(a, b) for a, b in zip(x, joined) if a != b]
                self.assertEqual(changes, [(s.INDEX['.'], s.INDEX['and'])])
                a, b = parse(data['swap3'][j])
                swapped.add(key(a))
                self.assertEqual(query, b)
                self.assertEqual([f[1:] for f in facts], [f[1:] for f in a])
                changed = [i for i in range(3) if a[i][0] != facts[i][0]]
                self.assertEqual(changed, [0, 1] if j % 6 < 3 else [1, 2])
                self.assertEqual(data['swap3'][j][1] != y, j % 3 in (0, 1))
            self.assertTrue(original.isdisjoint(swapped))

    def test_reproducible(self):
        def first(seed):
            return list(islice(s.training(seed), 10))
        self.assertEqual(first(101), first(101))
        self.assertNotEqual(first(101), first(211))
        self.assertEqual(s.cases(), s.cases('test'))
        self.assertNotEqual(s.cases('val'), s.cases('test'))
        with self.assertRaises(ValueError):
            s.cases('train')


if __name__ == '__main__':
    unittest.main()
