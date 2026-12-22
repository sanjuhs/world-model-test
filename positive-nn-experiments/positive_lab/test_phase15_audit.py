"""Small synthetic controls for the data audit and transfer breakdown."""
import unittest

import numpy as np

from . import phase15_audit as audit, phase15_transfer as transfer


class DataAuditTests(unittest.TestCase):
    def test_exact_boundary_and_scope(self):
        row = dict(text='The park.\nQ: Where?\nA: The park.', mode='qa')
        self.assertEqual(audit.split(row), ('The park.', 'Where?', ' The park.'))
        with self.assertRaises(ValueError):
            audit.split(dict(row, mode='lm'))
        with self.assertRaises(ValueError):
            audit.read_v2('train_2', None)

    def test_forks_use_same_prefix(self):
        self.assertEqual(audit.branching([[8, 2, 6], [8, 3, 7]]), [[1], [1]])
        self.assertEqual(audit.branching([[8, 2], [8, 3], [9, 3]]), [[0,1], [0,1], [0]])

    def test_family_counting_and_unequal_answers(self):
        args = dict(source='social', task='speaker', family='F', question='Who?')
        rows = [dict(**args, prompt=[2,3,4], suffix=[8,7,17,3], tokens=7),
                dict(**args, prompt=[3,2,4], suffix=[8,6,5,17,3], tokens=8)]
        counts = audit.family_stats(rows)
        self.assertEqual(counts['prompt_token_bags_match'], 1)
        self.assertEqual(counts['branching_targets'], 2)
        self.assertEqual(counts['content'], 5)
        self.assertEqual(counts['extra_positions'], 15)
        self.assertEqual(counts['different_answer_length'], 1)
        self.assertEqual(counts['edit_distance_tokens']['median'], 3)
        with self.assertRaises(ValueError):
            audit.family_stats(rows[:1])
        with self.assertRaises(ValueError):
            audit.family_stats([rows[0], dict(rows[1], question='Where?')])

    def test_per_step_weight_differs_from_corpus_density(self):
        values = audit.coefficients(np.array([50,100]), np.array([2,0]), np.array([6,0]))
        self.assertAlmostEqual(values['contrast']['mean'], .6)
        self.assertAlmostEqual(values['contrast']['corpus'], .4)
        self.assertAlmostEqual(values['answer']['mean'], .54)
        self.assertAlmostEqual(values['answer']['corpus'], .36)
        self.assertAlmostEqual(values['answer']['active_mean'], 1.08)

    def test_seen_answers_do_not_require_seen_questions(self):
        training = {('Where?', ' A.'), ('Who?', ' B.')}
        validation = [('Which?', ' A.'), ('Which?', ' B.'), ('Which?', ' C.')]
        out = audit.support(training, validation, [(0,1), (0,2)])
        self.assertEqual((out['questions_seen'], out['answers_seen']), (0,2))
        self.assertEqual((out['both_seen'], out['one_seen']), (1,1))

    def test_alignment_and_matched_churn(self):
        group = dict(group='f', task='t')
        index = {('a','b'): group, ('c','d'): group}
        records = [dict(**group, ids=['d','c'], exact=True, choice='unchanged'),
                   dict(**group, ids=['a','b'], exact=False, choice='correct')]
        baseline = transfer.align(records, index)
        update = transfer.align([dict(records[0], exact=False, choice='correct'),
                                 dict(records[1], exact=True, choice='reversed')], index)
        stats = transfer.compare(index, dict(baseline=baseline, answer=update))['answer']
        self.assertEqual(stats['generated'], dict(hits=1, gained=1, lost=1))
        self.assertEqual(stats['preferred'], dict(hits=1, gained=1, lost=1))
        self.assertEqual(stats['reversed'], 1)
        with self.assertRaises(ValueError):
            transfer.align(records[:1], index)
        with self.assertRaises(ValueError):
            transfer.align(records+records, index)


if __name__ == '__main__':
    unittest.main()
