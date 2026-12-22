"""Check the public data stream independently of the generator's layout logic."""
from collections import Counter, defaultdict
from itertools import combinations, islice
import unittest

from . import varied_owners as d

DOT = d.INDEX['.']
THE = d.INDEX['the']
FRAMES = {d.encode(text): key for key, text in d.FRAMES.items()}
ACTIONS = {d.encode(text) for family in d.ACTIONS for text in family}


def unpack(row):
    ids, y = row
    start, clauses = 0, []
    for i, token in enumerate(ids):
        if token == DOT:
            assert i-start in (4, 5, 6) and ids[i-2] == THE
            action = ids[start+1:i-2]
            assert action in ACTIONS
            clauses.append((ids[start], ids[i-1], action))
            start = i+1
    people, nouns, _ = zip(*clauses)
    assert len(set(people)) == len(set(nouns)) == len(clauses)
    assert all(d.VOCAB[p] in d.NAMES for p in people)
    assert all(d.VOCAB[n] in d.NOUNS for n in nouns)
    assert dict(zip(people, nouns))[ids[-1]] == y
    return tuple(clauses), FRAMES[ids[start:-1]], ids[-1]


def assignments(clauses):
    return tuple((p, noun) for p, noun, _ in clauses)


def parts(clauses, rules):
    nouns = sorted(d.VOCAB[noun] for _, noun, _ in clauses)
    return Counter(rules[pair] for pair in combinations(nouns, 2))


class TestVariedOwners(unittest.TestCase):
    def test_partition_vocab_and_lengths(self):
        self.assertEqual((len(d.NAMES), len(d.NOUNS), len(d.VOCAB)), (20, 25, 61))
        self.assertEqual(len(set(d.VOCAB)), len(d.VOCAB))
        rules = d.pairs()
        self.assertEqual(set(rules), set(combinations(sorted(d.NOUNS), 2)))
        for split, degree in (('train', 20), ('val', 2), ('test', 2)):
            nouns = Counter(w for pair, part in rules.items() if part == split for w in pair)
            self.assertEqual(nouns, Counter(dict.fromkeys(d.NOUNS, degree)))
        self.assertEqual({f: len(text.split())+1 for f, text in d.FRAMES.items()},
                         dict(short=5, full=6, long=7, alternate=6, brief=4))
        self.assertEqual(len(FRAMES), 5)
        self.assertEqual(d.decode(d.encode('Ada held the pear .')), 'Ada held the pear .')

    def test_all_training_examples(self):
        rules = d.pairs()
        words = [Counter(), Counter()]
        layouts = [defaultdict(Counter), defaultdict(Counter)]
        margins = [Counter(), Counter()]
        seen, counts = set(), Counter()
        streams = [d.training(181, mixed) for mixed in (False, True)]
        for a, b in zip(*streams, strict=True):
            ca, frame, q = unpack(a)
            cb, other, who = unpack(b)
            story = assignments(ca)
            n = len(story)
            counts[n] += 1
            key = tuple(sorted(story))
            self.assertNotIn(key, seen)
            seen.add(key)
            self.assertEqual((story, frame, q, a[1]), (assignments(cb), other, who, b[1]))
            self.assertIn(frame, d.TRAIN_FRAMES)
            self.assertEqual(set(parts(ca, rules)), {'train'})
            role = story.index((q, a[1]))
            for i, (row, clauses) in enumerate(((a, ca), (b, cb))):
                ids, _ = row
                words[i].update(ids)
                self.assertLessEqual(len(ids), d.MAX_TRAIN_LENGTH)
                actions = tuple(action for _, _, action in clauses)
                self.assertEqual(len(set(map(len, actions))) > 1, bool(i))
                layouts[i][n, frame, actions][role] += 1
                for pos, action in enumerate(actions):
                    margins[i][n, frame, role, pos, action] += 1
        self.assertEqual(counts, {2: 50_004, 3: 49_896})
        self.assertEqual(len(seen), d.TRAIN_SIZE)
        self.assertEqual(margins[0], margins[1])
        self.assertEqual(words[0], words[1])
        self.assertEqual(set(words[0]), set(range(len(d.VOCAB))))
        self.assertEqual(sum(words[0].values()), 50_004*18 + 49_896*24)
        for hist in layouts:
            for (n, _, _), roles in hist.items():
                self.assertEqual(set(roles), set(range(n)))
                self.assertEqual(len(set(roles.values())), 1)  # no layout-only answer slot
        for n, expected in ((2, 6), (3, 24)):
            for frame in d.TRAIN_FRAMES:
                counts = Counter()
                for (size, f, actions), roles in layouts[1].items():
                    if (size, f) == (n, frame):
                        counts[tuple(map(len, actions))] += sum(roles.values())
                self.assertEqual(len(counts), expected)
                self.assertEqual(len(set(counts.values())), 1)

    def test_all_heldout_groups(self):
        rules = d.pairs()
        for split in ('val', 'test'):
            for n in (2, 3, 4):
                data = [d.heldout(n, mixed, split) for mixed in (False, True)]
                seen, pairs = set(), Counter()
                words = [Counter(), Counter()]
                for ds in data:
                    self.assertEqual(set(ds), set(d.FRAMES))
                    self.assertEqual({len(rows) for rows in ds.values()}, {450*2*n})
                for start in range(0, d.EVAL_SCENES*2*n, 2*n):
                    templates = [unpack(ds['full'][start])[0] for ds in data]
                    story = assignments(templates[0])
                    self.assertEqual(story, assignments(templates[1]))
                    key = tuple(sorted(story))
                    self.assertNotIn(key, seen)
                    seen.add(key)
                    links = parts(templates[0], rules)
                    self.assertEqual(links[split], 1)
                    self.assertEqual(links['train'], n*(n-1)//2-1)
                    for pair in combinations(sorted(d.VOCAB[y] for _, y in story), 2):
                        if rules[pair] == split:
                            pairs[pair] += 1
                    for i, ds in enumerate(data):
                        self.assertEqual(len({len(a) for _, _, a in templates[i]}) > 1, bool(i))
                        for frame, rows in ds.items():
                            for j, row in enumerate(rows[start:start+2*n]):
                                words[i].update(row[0])
                                self.assertLessEqual(len(row[0]), d.MAX_LENGTH)
                                order = templates[i] if j < n else templates[i][::-1]
                                clauses, actual, q = unpack(row)
                                self.assertEqual((clauses, actual), (order, frame))
                                self.assertEqual((q, row[1]), story[j % n])
                self.assertEqual(len(seen), 450)
                self.assertEqual((len(pairs), set(pairs.values())), (25, {18}))
                self.assertEqual(words[0], words[1])

    def test_reproducibility_and_arguments(self):
        sample = lambda seed: list(islice(d.training(seed, mixed=True), 24))
        self.assertEqual(sample(101), sample(101))
        self.assertNotEqual(sample(101), sample(181))
        self.assertEqual(d.heldout(2), d.heldout(2))
        self.assertNotEqual(d.heldout(2), d.heldout(2, split='val'))
        for size, split in ((1, 'test'), (5, 'test'), (2, 'train')):
            with self.assertRaises(ValueError):
                d.heldout(size, split=split)


if __name__ == '__main__':
    unittest.main()
