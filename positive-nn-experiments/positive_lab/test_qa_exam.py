"""Synthetic fixtures and v1 validation only. No test corpus is opened."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from . import qa_exam as exam


class QAExamTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        exam.OUT.mkdir(exist_ok=True, parents=True)
        tmp = tempfile.TemporaryDirectory(dir=exam.OUT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_locked_before_data(self):
        with patch.object(exam.final_exam, 'unlock', side_effect=exam.final_exam.Locked('missing')) as unlock, \
                patch.object(exam, 'inputs') as inputs, patch.object(exam, 'records') as records:
            with self.assertRaisesRegex(exam.final_exam.Locked, 'missing'):
                exam.run()
            self.assertEqual(unlock.call_args.args[-1], [])
            unlock.side_effect = None
            unlock.return_value = [(None, dict(model='signed', seed=101))]*12
            with self.assertRaisesRegex(exam.final_exam.Locked, 'twelve'):
                exam.run()
            inputs.assert_not_called()
            records.assert_not_called()

    def test_training_only_per_task_majority(self):
        def row(task, a, mode='qa', split='train'):
            return dict(task=task, answer=a, mode=mode, split=split)
        rows = [row('A','yes'), row('A','no'), row('A','yes','writing'),
                row('B','yes'), row('B','yes'), row('B','no'), row('B','no','lm')]
        self.assertEqual(exam.train_majority(rows), {'A':'no','B':'yes'})
        with self.assertRaises(ValueError):
            exam.train_majority([*rows, row('A','yes', split='val')])

    def test_full_validation_counts(self):
        manifest = json.loads((exam.loader.DATA / 'manifest.json').read_text())
        rows = list(exam.records('val', manifest))
        self.assertEqual(len(rows), 3088)
        self.assertEqual(len({r['task'] for r in rows}), 83)
        result = exam.summarize(rows, [True]*len(rows))
        self.assertEqual(result['all']['groups'], 189)
        self.assertEqual(result['all']['group_hits'], 189)
        self.assertEqual(sum(s['n'] for s in result['lesson'].values()), 3088)
        self.assertEqual(sum(s['n'] for s in result['task'].values()), 3088)
        self.assertEqual(result['task']['statement_kind']['groups'], 8)
        self.assertEqual(result['task']['statement_kind']['n'], 51)
        self.assertEqual(result['task']['object_part']['n'], 83)

    def test_pair_and_quartet_exact(self):
        rows = [dict(id=str(i), question='?', lesson=1, answer=str(i), group='pair',
                     task='identify_item') for i in range(2)]
        rows += [dict(id=f's{i}', question='?', lesson=4, answer=str(i), group='four',
                      task='statement_kind') for i in range(4)]
        result = exam.summarize(rows, [True,True,False,True,True,True])
        self.assertAlmostEqual(result['all']['exact'], 5/6)
        self.assertEqual(result['all']['group_exact'], .5)
        self.assertEqual(result['task']['statement_kind']['group_exact'], 0.)
        with self.assertRaises(ValueError):
            exam.summarize(rows[:-1], [True]*5)

    def test_unrestricted_greedy_and_end_marker(self):
        manifest = json.loads((exam.loader.DATA / 'manifest.json').read_text())
        first = next(exam.records('val', manifest))
        prepared = exam.prepare([first])
        cases, jobs = prepared
        _, _, prefix, target = jobs[0]
        self.assertEqual(set(cases[0]), {'prompt','answer','suite'})
        self.assertEqual(prefix[0], exam.loader.BOS)
        self.assertEqual(target[-1], exam.loader.EOS)
        self.assertEqual(len(prefix)-1+len(target), first['tokens'])

        class Scripted:
            def __init__(self, failure):
                self.failure = failure
            def eval(self):
                return self
            def encode(self, x):
                return [torch.arange(x.shape[1])[None, :, None]], None
            def logits(self, state):
                step = state[:, 0] - len(prefix) + 1
                ids = torch.tensor(target)[step]
                ids[step == self.failure] = exam.loader.PAD
                return torch.nn.functional.one_hot(ids, 4096).float()

        self.assertEqual(exam.predict(Scripted(-1), prepared), [True])
        for bad in (0, len(target)-2, len(target)-1):
            self.assertEqual(exam.predict(Scripted(bad), prepared), [False])

    def test_cache_key_covers_weights_and_inputs(self):
        rows = [dict(id='x', task='count', lesson=1)]
        compute = Mock(return_value=[True])
        for source, weights in [('a','a'),('a','a'),('a','b'),('b','b')]:
            model = dict(model='A', seed=101, checkpoint_sha256=weights)
            exam.cached(self.root, {'data':source}, model, rows, compute)
        self.assertEqual(compute.call_count, 3)

    def test_validation_summary_and_reuse(self):
        def records(split, manifest):
            self.assertIn(split, ('train','val'))
            return [dict(id=str(i), split=split, task='number', answer='5', lesson=i, mode='qa')
                    for i in range(1,5)]
        models = [(None, dict(model='signed', seed=101, checkpoint_sha256='abc'))]
        with patch.object(exam, 'OUT', self.root), patch.object(exam, 'cohort', return_value=models), \
                patch.object(exam, 'inputs', return_value={}), patch.object(exam,'records',side_effect=records), \
                patch.object(exam,'prepare'), patch.object(exam,'predict',return_value=[True]*4) as score, \
                patch('builtins.print'):
            exam.run(dev=True)
            exam.run(dev=True)
        self.assertEqual(score.call_count, 1)
        text = (self.root/'val'/'README.md').read_text()
        self.assertIn('Oracle task majority', text)
        self.assertIn('4/4 (100.0%)', text)


if __name__ == '__main__':
    unittest.main()
