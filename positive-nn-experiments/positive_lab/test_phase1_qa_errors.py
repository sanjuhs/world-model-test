"""Synthetic matched-answer tables only."""
import unittest

from . import phase1_qa_errors as q


def example(greedy, choice):
    n = len(greedy)
    family = dict(source='social', task='statement', family='f', level=4,
                  ids=list(range(n)), answers=list('abcd'[:n]))
    jobs, pred = [], []
    # Last row is the blind control. Its match must not affect the counts.
    for i, (g, c) in enumerate(zip([*greedy, 0], [*choice, 1])):
        for j in range(n):
            jobs.append(([i+5], [j+10, q.qa.EOS]))
            pred.append((-.1 if c == j else -1., g == j))
    return [family], jobs, pred


class MatchedAnswerErrors(unittest.TestCase):
    def test_partition_and_forced_choice(self):
        groups, summary = q.classify(*example([0, 0, None, 3], [0, 1, 2, 3]))
        c = q.counts(groups)
        q.verify(c, summary['all'])
        self.assertEqual([c[k] for k in q.CATEGORIES], [2, 1, 1])
        self.assertEqual(c['forced_families'], 1)
        self.assertEqual(c['exact_families'], 0)
        self.assertEqual(c['same_answer_families'], 0)

    def test_no_repetition_inferred_from_unmatched_text(self):
        for guess, same, outside in [([1, 1], 1, 0), ([None, None], 0, 1), ([0, None], 0, 0)]:
            groups, _ = q.classify(*example(guess, [1, 1]))
            c = q.counts(groups)
            self.assertEqual(c['same_answer_families'], same)
            self.assertEqual(c['all_outside_families'], outside)

    def test_complete_families_and_transitions(self):
        a, _ = q.classify(*example([1, None], [0, 1]))
        b, _ = q.classify(*example([0, 1], [0, 1]))
        self.assertEqual(q.counts(b)['both_families'], 1)
        matrix = q.transition(a, b)
        self.assertEqual(matrix['wrong_alternative']['correct'], 1)
        self.assertEqual(matrix['outside']['correct'], 1)
        b[0]['ids'].reverse()
        with self.assertRaises(ValueError):
            q.transition(a, b)

    def test_duplicate_match_and_incomplete_tail_rejected(self):
        f, jobs, pred = example([0, 1], [0, 1])
        pred[1] = (-1., True)
        with self.assertRaisesRegex(ValueError, 'multiple'):
            q.classify(f, jobs, pred)
        jobs[0][1].pop()
        with self.assertRaisesRegex(ValueError, 'complete'):
            q.classify(f, jobs, pred)


if __name__ == '__main__':
    unittest.main()
