"""Phase 1.5 evaluation checks using synthetic examples only."""
import unittest

import torch

from . import phase15_score as score, phase15_score_report as report


def entry(arm, a, b, ppl=14.):
    row = dict(arm=arm, families=a, v1_pairs=b, prose_ppl=ppl)
    return dict(row, gate=report.gate(row, 14.))


class ScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_binary_resampling_threshold(self):
        for n in (139, 306):
            for hits in (0, 3, 4, n):
                result = report.hit_interval(hits, n)
                self.assertEqual(result['ci'][0] > 0, hits >= 4)
                self.assertEqual(result['zero_probability'] < .025, hits >= 4)

    def test_full_precision_ppl_and_both_gates(self):
        self.assertTrue(entry('contrast', 4, 4)['gate']['passed'])
        self.assertFalse(entry('answer', 4, 4, 14.0000001)['gate']['passed'])
        for a,b in [(3, 100),(150, 3)]:
            self.assertFalse(entry('answer', a, b, 12.)['gate']['passed'])

    def test_prespecified_ranking(self):
        base = entry('baseline', 0, 0)
        self.assertIsNone(report.winner([base, entry('answer', 0, 5), entry('contrast', 2, 2)]))
        for a,b in [((10,10,14.),(8,20,13.)), ((9,15,14.),(9,10,13.)), ((7,7,13.),(7,7,14.))]:
            self.assertEqual(report.winner([base, entry('answer',*a), entry('contrast',*b)]), 'answer')

    def test_pair_choices_are_distinct(self):
        cases = [(0,1,'correct'), (1,0,'reversed'), (1,1,'unchanged'), (0,None,'tied'), (1,3,'other_change')]
        for a,b,expected in cases:
            self.assertEqual(score.direction(a,b,0,1), expected)

    def test_quartet_and_binary_contrasts(self):
        row = dict(ids=list(range(4)), answers=list('abcd'), choice=[2,2,3,2],
                   exact=[True,True,False,True], logp=[
                       [-2,-3,-1,-5],[-4,-3,-1,-6],[-3,-4,-5,-1],[-4,-3,-1,-7]])
        pairs = score.pair_detail(row)
        self.assertEqual(len(pairs), 6)
        self.assertEqual(sum(p['exact'] for p in pairs), 3)
        self.assertEqual(pairs[0]['choice'], 'unchanged')
        self.assertEqual(pairs[0]['binary_choice'], 'correct')
        self.assertEqual(pairs[-1]['choice'], 'reversed')
        self.assertEqual(score.choices([dict(pairs=pairs)])['pairs'], 6)

    def test_outside_candidates_can_repeat_only_if_complete(self):
        eos = score.old.QA.EOS
        jobs = [([2], [k, eos]) for _ in range(3) for k in (5, 6)]
        g = dict(ids=['a','b'], greedy=[None,None])
        score.verify_decodes([g], jobs, [[7,eos],[7,eos]])
        self.assertTrue(g['repeated_complete'])
        score.verify_decodes([g], jobs, [[7,7],[7,7]])
        self.assertFalse(g['repeated_complete'])
        with self.assertRaisesRegex(ValueError, 'disagree'):
            score.verify_decodes([g], jobs, [[5,eos],[7,eos]])

    def test_same_answer_count_and_question_only(self):
        groups = [dict(ids=['a','b'], greedy=[1,1], choice=[0,1], question_exact=[True,False],
                       question_choice=0, generated_ids=[[6,3],[6,3]], repeated_complete=True,
                       pairs=[dict(choice='correct', binary_choice='correct', exact=False)])]
        row = score.diagnostic(groups)
        self.assertEqual((row['same_answer_families'], row['repeated_complete']), (1,1))
        self.assertEqual((row['blind_exact'], row['blind_whole']), (1,0))
        self.assertEqual(row['two_way']['correct'], 1)
        self.assertEqual(row['exact_pairs'], 0)

    def test_transitions_require_matching_identities(self):
        r = report.matched_outcomes(dict(x=True,y=True,z=False), dict(y=True,x=False,z=True))
        self.assertEqual((r['retained'],r['gained'],r['lost'],r['net']), (1,1,1,0))
        with self.assertRaisesRegex(ValueError, 'Unmatched'):
            report.matched_outcomes(dict(x=True), dict(y=True))

    def test_trigram_repetition_within_sample_only(self):
        r = report.repetition([dict(generated_ids=[5,6,7,5,6,7,3], ended=True),
                               dict(generated_ids=[5,6,7], ended=False)])
        self.assertEqual(r, dict(repeated=1,total=5,fraction=.2))


if __name__ == '__main__':
    unittest.main()
