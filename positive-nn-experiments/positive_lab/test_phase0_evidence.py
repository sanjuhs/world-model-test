"""Synthetic passage controls for the frozen Phase 0 probe."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import phase0_evidence as ev


def sample():
    rows = [dict(id=str(i), task='identify_item', mode='qa', lesson=1, stage=1, split='val',
                 group='one', context=name, question='Which?', answer=name)
            for i, name in enumerate(('red', 'blue'))]
    prepared = SimpleNamespace(fingerprint=ev.evidence._fingerprint(rows),
                               full='original', question_only='blank', shuffled='shuffle',
                               swaps='swaps', swap_pairs=((0, 1), (1, 0)), shuffle_pairs=((1, 0), (0, 1)),
                               prompt_lengths=(7, 7))
    return rows, prepared, {}


class PassageProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_swaps_compare_candidates_under_each_passage(self):
        rows, p, _ = sample()
        # First answer has higher probability under either passage. A response
        # to the passage alone is insufficient for a preference reversal.
        a = ev._assignment_pairs(rows, p, ([False, False], [-1., -6.]), ([], [-2., -7.]))
        self.assertEqual(a, dict(n=1, both_correct=0, both_preferred=0))
        a = ev._assignment_pairs(rows, p, ([True, False], [-1., -6.]), ([], [-7., -2.]))
        self.assertEqual(a, dict(n=1, both_correct=0, both_preferred=1))
        a = ev._assignment_pairs(rows, p, ([False, False], [-1., -6.]), ([], [-6., -2.]))
        self.assertEqual(a['both_preferred'], 0)

    def test_changes_must_preserve_the_question_and_change_answer(self):
        rows, p, _ = sample()
        for key in ('question', 'context', 'answer'):
            replacement = rows[0][key] if key != 'question' else 'Who?'
            altered = [rows[0], {**rows[1], key: replacement}]
            with self.assertRaisesRegex(ValueError, 'assignment'):
                ev._assignment_pairs(altered, p, ([True, True], [-1., -1.]), ([], [-7., -2.]))

    def test_matched_subset_and_multiplicity(self):
        rows, _, _ = sample()
        c = ev._contrast(rows, ([True, False], [-1., -5.]), ([True], [-3.]), [1])
        self.assertEqual(c['all']['delta'], -1.)
        self.assertEqual(c['all']['logp_gain'], -2.)

    def test_full_report_and_mode_restoration(self):
        net = torch.nn.Identity().train()
        answers = [([True, True], [-1., -1.]), ([False, True], [-5., -1.]),
                   ([True, False], [-1., -4.]), ([False, False], [-4., -4.])]
        with patch.object(ev, '_score', side_effect=answers):
            result = ev.evaluate(net, sample())
        self.assertTrue(net.training)
        self.assertEqual(result['shuffled']['all']['logp_gain'], 1.5)
        self.assertEqual(result['assignments']['both_correct'], 1)
        report = dict(results=[dict(kind='toy', seed=101, scores=result)], missing=['not_available'])
        json.dumps(report, allow_nan=False)
        self.assertIn('Incomplete cohort', ev.markdown(report))
        with patch.object(ev, '_score', side_effect=RuntimeError('stop')):
            with self.assertRaises(RuntimeError):
                ev.evaluate(net, sample())
        self.assertTrue(net.training)

    def test_v1_validation_boundary(self):
        rows, p, _ = sample()
        for reject in ('train', 'test'):
            with self.assertRaisesRegex(ValueError, 'validation'):
                ev.evaluate(torch.nn.Identity(), ([dict(rows[0], split=reject), rows[1]], p, {}))

    def test_score_uses_full_vocabulary_punctuation_and_eos(self):
        torch.manual_seed(42)
        net = ev.train.Phase0LM('nonneg_asym', 16, dim=16, layers=2, heads=1, length=10)
        jobs = [(0, 'a', [2, 4, 5], [6, 7, 3])]
        batch = ([dict(suite='qa', prompt='Which?', answer='a')], jobs)
        hits, lp = ev._score(ev.qa.social_exam.FinalExit(net), batch)
        with torch.inference_mode():
            pred = net(torch.tensor([[2, 4, 5, 6, 7]]))[0, 2:]
        self.assertAlmostEqual(lp[0], float(pred.log_softmax(-1)[range(3), [6, 7, 3]].sum()), places=5)
        self.assertEqual(hits[0], pred.argmax(-1).tolist() == [6, 7, 3])


if __name__ == '__main__':
    unittest.main()
