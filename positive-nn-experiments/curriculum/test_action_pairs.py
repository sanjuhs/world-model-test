"""Check observable prompts, answer alignment and combinatorial controls."""
from collections import Counter, defaultdict
from itertools import combinations, islice
import unittest

from . import action_pairs as d
from . import scope_data as scope


def parse(row):
    facts, q, answer = row
    assert isinstance(facts, tuple) and isinstance(q, tuple)
    clauses, start = [], 0
    for i, token in enumerate(facts):
        if token == d.INDEX['.']:
            actor, action, obj = facts[start], facts[start+1:i-2], facts[i-1]
            assert actor in d.PEOPLE and action in d.ACTIONS and obj in d.OBJECTS
            assert facts[i-2] == d.INDEX['the']
            clauses.append((actor, action, obj))
            start = i+1
    assert start == len(facts)
    assert len({n for _, _, n in clauses}) == len(clauses)
    assert len({(a, v) for a, v, _ in clauses}) == len(clauses)
    assert len({v for _, v, _ in clauses}) == 2
    assert set(Counter(v for _, v, _ in clauses).values()) == {len(clauses)//2}
    if q[0] == d.INDEX['the']:
        q = q[1:]
    assert q[0] == d.INDEX['item'] and q[-2] == d.INDEX['by']
    target = (q[-1], q[1:-2], answer)
    return tuple(clauses), clauses.index(target)


def pairs(clauses):
    return combinations(sorted(noun for _, _, noun in clauses), 2)


class TestActionPairs(unittest.TestCase):
    def test_splits(self):
        self.assertEqual(d.VOCAB, scope.VOCAB)
        self.assertEqual(d.INDEX, scope.INDEX)
        self.assertEqual(len(d.VOCAB), 62)
        self.assertEqual(set(d.HELDOUT), set(d.PEOPLE))
        self.assertEqual(Counter(d.HELDOUT.values()), Counter(dict.fromkeys(d.ACTIONS, 5)))
        rules, old = d.noun_pairs(), scope.pairs()
        self.assertEqual(set(rules), set(combinations(sorted(d.OBJECTS), 2)))
        self.assertEqual(Counter(rules.values()), dict(train=250, val=25, test=25))
        for split, degree in (('train', 20), ('val', 2), ('test', 2)):
            uses = Counter(t for pair, s in rules.items() if s == split for t in pair)
            self.assertEqual(uses, Counter(dict.fromkeys(d.OBJECTS, degree)))
        for (a, b), split in rules.items():
            if split != 'train':
                self.assertEqual(old[tuple(sorted((d.VOCAB[a], d.VOCAB[b])))], 'train')

    def test_both_training_streams(self):
        rules = d.noun_pairs()
        seen = set()
        slots = [defaultdict(lambda: [0]*4) for _ in range(2)]
        events = [Counter(), Counter()]
        questions, positions = Counter(), Counter()
        words = [Counter(), Counter()]
        streams = d.training(181), d.training(181, repeated=False)
        for a, b in zip(*streams, strict=True):
            (ca, slot), (cb, other) = parse(a), parse(b)
            self.assertEqual((a[1:], slot), (b[1:], other))
            self.assertEqual(a[1][0], d.INDEX['item'])
            self.assertEqual({len(ca), len(cb)}, {4})
            self.assertEqual(set(Counter(p for p, _, _ in ca).values()), {2})
            self.assertEqual(len({p for p, _, _ in cb}), 4)
            self.assertTrue(all(rules[p] == 'train' for p in pairs(ca)))
            asked = ca[slot][1]
            for x, y in zip(ca, cb):
                self.assertEqual(x[1:], y[1:])
                self.assertEqual(x[0] == y[0], x[1] == asked)
            questions[ca[slot][:2]] += 1
            positions[slot] += 1
            for s, (row, clauses) in enumerate(((a, ca), (b, cb))):
                assignment = tuple(sorted(clauses))
                self.assertNotIn(assignment, seen)
                seen.add(assignment)
                layout = tuple((p, v) for p, v, _ in clauses)
                slots[s][layout][slot] += 1
                events[s].update(layout)
                words[s].update(row[0]+row[1])
        self.assertEqual(len(seen), 2*d.TRAIN_SIZE)
        for dataset in slots:
            for counts in dataset.values():
                self.assertEqual(len(set(counts)), 1)
        self.assertEqual(words[0], words[1])
        unused = set(d.encode('carefully gently handled find show me and'))
        self.assertEqual(set(words[0]), set(range(62)) - unused)
        for split in ('val', 'test'):
            for rows in d.cases(split).values():
                self.assertTrue(all(not unused.intersection(x+q) for x, q, _ in rows))
        self.assertEqual(sum(words[0].values()), 1_831_680)
        self.assertEqual(positions, Counter(dict.fromkeys(range(4), 17280)))
        allowed = {(p, v) for p in d.PEOPLE for v in d.ACTIONS if d.HELDOUT[p] != v}
        self.assertEqual(events[0], events[1])
        self.assertEqual(events[0], Counter(dict.fromkeys(allowed, 4608)))
        self.assertEqual(questions, Counter(dict.fromkeys(allowed, 1152)))

    def test_scenes(self):
        rules = d.noun_pairs()
        for split in ('val', 'test'):
            data = d.cases(split)
            self.assertEqual(set(data), set(d.COUNTS))
            for case, rows in data.items():
                n = d.COUNTS[case]
                novel = case in ('novel4', 'rephrase4', 'novel6')
                self.assertEqual(len(rows), 400*2*n)
                seen, holds, unseen = set(), Counter(), Counter()
                for start in range(0, len(rows), 2*n):
                    group = rows[start:start+2*n]
                    clauses, _ = parse(group[0])
                    self.assertEqual(len(clauses), n)
                    self.assertEqual(len({p for p, _, _ in clauses}), n if case == 'unique4' else n//2)
                    self.assertNotIn(tuple(sorted(clauses)), seen)
                    seen.add(tuple(sorted(clauses)))
                    hold = [p for p in pairs(clauses) if rules[p] != 'train']
                    self.assertEqual(len(hold), 1)
                    self.assertEqual(rules[hold[0]], split)
                    holds.update(hold)
                    self.assertEqual(sum(d.HELDOUT[p] == v for p, v, _ in clauses), int(novel))
                    for j, row in enumerate(group):
                        facts, k = parse(row)
                        self.assertEqual(facts, clauses if j < n else clauses[::-1])
                        self.assertEqual(facts[k], clauses[j % n])
                        self.assertEqual(row[1:], group[j % n][1:])
                        self.assertEqual(row[1][0] == d.THE, case == 'rephrase4')
                        person, action, _ = facts[k]
                        is_new = d.heldout_pair(row[1][-1], row[1])
                        self.assertEqual(is_new, d.HELDOUT[person] == action)
                        if is_new:
                            unseen[person] += 1
                self.assertEqual((len(holds), set(holds.values())), (25, {16}))
                self.assertEqual(unseen, Counter(dict.fromkeys(d.PEOPLE, 40)) if novel else Counter())

    def test_matched_cases_and_verb_pairs(self):
        for split in ('val', 'test'):
            data = d.cases(split)
            for i, row in enumerate(data['novel4']):
                self.assertEqual(data['rephrase4'][i], (row[0], (d.THE,)+row[1], row[2]))
                ca, slot = parse(row)
                for other in ('familiar4', 'unique4'):
                    cb, j = parse(data[other][i])
                    self.assertEqual(j, slot)
                    self.assertEqual([c[1:] for c in ca], [c[1:] for c in cb])
                familiar, _ = parse(data['familiar4'][i])
                self.assertEqual(sum(a != b for a, b in zip(ca, familiar)), 2)
            for case, rows in data.items():
                use = Counter()
                for i, j in d.verb_pairs(rows):
                    x, q, y = rows[i]
                    z, r, t = rows[j]
                    self.assertEqual((x, q[-1]), (z, r[-1]))
                    self.assertNotEqual(q, r)
                    self.assertNotEqual(y, t)
                    self.assertFalse(d.heldout_pair(r[-1], r))
                    use.update([i, j])
                self.assertEqual(use, Counter() if case == 'unique4' else Counter(range(len(rows))))

    def test_seed(self):
        def sample(seed):
            return list(islice(d.training(seed), 20))
        self.assertEqual(sample(181), sample(181))
        self.assertNotEqual(sample(181), sample(223))
        self.assertEqual(d.cases(), d.cases('test'))
        self.assertNotEqual(d.cases('val'), d.cases('test'))
        with self.assertRaises(ValueError):
            d.cases('train')


if __name__ == '__main__':
    unittest.main()
