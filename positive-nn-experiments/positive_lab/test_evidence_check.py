"""Read-only validation probes. Run with .venv/bin/python -B -m unittest positive_lab.test_evidence_check."""
import json
import unittest
from unittest.mock import patch

import torch

from . import evidence_check as e


class EvidenceCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.manifest, cls.digest = e.qa.social_exam.primary_manifest()
        cls.rows = list(e.qa.records('val', cls.manifest))
        cls.p = e.prepare(cls.rows)

    def test_question_only_and_saved_answer_boundaries(self):
        self.assertEqual(len(self.rows), 3088)
        full_targets = {i:tgt for i, _, _, tgt in self.p.full[1]}
        blank_targets = {i:tgt for i, _, _, tgt in self.p.question_only[1]}
        self.assertEqual(full_targets, blank_targets)
        for r, case in zip(self.rows, self.p.question_only[0], strict=True):
            self.assertEqual(case['prompt'], f"\nQ: {r['question']}\nA:")
            self.assertEqual(case['answer'], r['answer'])
            self.assertNotIn('task', case)

    def test_same_length_shuffle_is_a_derangement(self):
        pairs = self.p.shuffle_pairs
        self.assertEqual(len(pairs), 2909)
        self.assertEqual(sorted(i for i,_ in pairs), sorted(j for _,j in pairs))
        self.assertEqual(len(set(i for i,_ in pairs)), len(pairs))
        for (i, j), size, case in zip(pairs, e._lengths(self.p.shuffled), self.p.shuffled[0], strict=True):
            r, d = self.rows[i], self.rows[j]
            self.assertNotEqual(i, j)
            self.assertNotEqual(r['context'], d['context'])
            self.assertNotEqual(r.get('group') or r['id'], d.get('group') or d['id'])
            self.assertEqual((r['task'], r['lesson']), (d['task'], d['lesson']))
            self.assertEqual(self.p.prompt_lengths[i], size)
            self.assertEqual(case['prompt'], f"{d['context']}\nQ: {r['question']}\nA:")
            self.assertEqual(case['answer'], r['answer'])

    def test_swaps_include_both_directions_and_original_labels(self):
        swaps = set(self.p.swap_pairs)
        self.assertEqual(len(swaps), 181*2 + 8*12)
        for (i,j), case in zip(self.p.swap_pairs, self.p.swaps[0], strict=True):
            a, b = self.rows[i], self.rows[j]
            self.assertIn((j,i), swaps)
            self.assertEqual(a['group'], b['group'])
            self.assertEqual(a['question'], b['question'])
            self.assertNotEqual(a['answer'], b['answer'])
            self.assertEqual(case['prompt'], self.p.full[0][j]['prompt'])
            self.assertEqual(case['answer'], a['answer'])

    def test_prepared_alignment_and_eval_mode_restoration(self):
        net = torch.nn.Identity().train()
        with self.assertRaises(ValueError):
            e.measure(net, list(reversed(self.rows)), self.p)
        with self.assertRaises(ValueError):
            e.prepare([dict(self.rows[0], split='train')])
        with patch.object(e.qa, 'predict', side_effect=RuntimeError('stop')):
            with self.assertRaisesRegex(RuntimeError, 'stop'):
                e.measure(net, self.rows, self.p)
        self.assertTrue(net.training)

    def test_contrast_is_paired(self):
        c = e._contrast([(True, True),(True,False),(True,False),(False,True),(False,False)])
        self.assertEqual((c['both'],c['full_only'],c['control_only'],c['neither']), (1,2,1,1))
        self.assertEqual(c['delta'], .2)
        self.assertIsNone(e._contrast([])['delta'])

    def test_signed_validation(self):
        path = e.qa.RUNS/'growing64'/'signed_101_s4.pt'
        if not (path.exists() and path.with_suffix('.json').exists()):
            self.skipTest('Signed 101 stage four has not finished')
        net, _ = e.qa.final_exam.complete(path, self.manifest, self.digest, primary=True)
        before = {name: x.clone() for name, x in net.state_dict().items()}
        result = e.measure(net, self.rows, self.p)
        json.dumps(result, allow_nan=False)
        self.assertFalse(net.training)
        for name, x in net.state_dict().items():
            self.assertTrue(torch.equal(before[name], x))
        self.assertEqual(result['full']['all']['n'], 3088)
        self.assertEqual(result['full']['all']['groups'], 189)
        self.assertEqual(result['question_only']['all']['group_hits'], 0)
        self.assertEqual(result['shuffled_same_length']['all']['n'], 2909)
        self.assertEqual(result['role_swaps_same_length']['all']['n'], 278)
        c = result['empty_context_change']['all']
        self.assertEqual(c['full_hits'], result['full']['all']['hits'])
        self.assertEqual(c['control_hits'], result['question_only']['all']['hits'])
        self.assertEqual(sum(c[k] for k in ('both','neither','full_only','control_only')), 3088)


if __name__ == '__main__':
    unittest.main()
