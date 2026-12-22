"""Development and synthetic fixtures only. Never read the reserved challenge."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from . import social_exam as exam
from .progression import ProgressiveLM


class SocialExamTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        exam.OUT.mkdir(exist_ok=True, parents=True)
        temp = tempfile.TemporaryDirectory(dir=exam.OUT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_lock_precedes_any_challenge_read(self):
        with patch.object(exam, 'inputs') as inputs, patch.object(exam, 'primary_manifest', return_value=({},'hash')), \
             patch.object(exam.final_exam, 'unlock', side_effect=exam.final_exam.Locked('incomplete')) as unlock:
            with self.assertRaisesRegex(exam.final_exam.Locked, 'incomplete'):
                exam.run(reserved=True)
            unlock.assert_called_once_with({}, 'hash', [])
            unlock.side_effect = None
            unlock.return_value = [(None, dict(model='signed',seed=101))]*12
            with self.assertRaisesRegex(exam.final_exam.Locked, 'twelve'):
                exam.run(reserved=True)
            with self.assertRaisesRegex(exam.final_exam.Locked, 'primary'):
                exam.run('tied64', True)
            inputs.assert_not_called()

    def test_dev_requires_published_stage_four(self):
        with patch.object(exam, 'RUNS', self.root), patch.object(exam.final_exam, 'complete') as complete:
            folder = self.root / 'growing64'
            folder.mkdir()
            for name in ('A_101_s3.pt','A_101_s3.json','B_101_s4.pt'):
                (folder / name).touch()
            self.assertEqual(exam.models('growing64', False), [])
            (folder / 'B_101_s4.json').touch()
            self.assertEqual(len(exam.models('growing64', False)), 1)
            self.assertEqual(complete.call_args.args[0].name, 'B_101_s4.pt')

    def test_dev_final_exit_matches_full_examiner(self):
        _, controls, rows = exam.inputs('growing64','dev')
        # Keep one complete group from each task for the network comparison.
        group_ids = {next(r['group'] for r in rows if r['task']==task) for task in exam.challenge.TASKS}
        cases = [r for r in rows if r['group'] in group_ids]
        refs = exam.challenge.audit(cases)
        self.assertEqual(controls['rows'], 768)
        tok = exam.tokenizers.Tokenizer.from_file(str(exam.examiner.TOKENIZER))
        jobs = exam.examiner.prepare(tok, cases)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            net = ProgressiveLM('signed', 16, 2).eval()
        original = exam.examiner.score(net, cases, jobs)
        results = exam.score(net, cases, jobs, refs)
        for x, y in zip(results['rows'], original):
            self.assertEqual(x['forced'], y['forced'][-1])
            self.assertEqual(x['greedy_exact'], y['greedy_exact'][-1])
            self.assertEqual(x['logp'], {k: v[-1] for k,v in y['logp'].items()})
        self.assertEqual(results['metrics']['statement_kind']['blind_ceiling'], .25)
        self.assertEqual(results['metrics']['belief_location']['blind_ceiling'], .5)

    def test_whole_group_requires_every_member(self):
        cases, controls = [], {}
        for task, n, blind in [('statement_kind', 4, 1), ('belief_location', 8, 4)]:
            controls[task] = dict(n=2*n, groups=2, word_bag_ceiling=2*blind)
            for i in range(2*n):
                cases.append(dict(task=task, group=f'{task}-{i//n}', forced=[i!=0],
                                  greedy_exact=[False]))
        metrics = exam.counts(cases, controls)
        for task, m in metrics.items():
            self.assertEqual(m['group_hits'], 1)
            self.assertEqual(m['all_correct'], .5)
            self.assertEqual(m['exact_hits'], 0)
            self.assertEqual(m['forced_hits'], m['n']-1)

    def test_cache_binds_model_and_inputs(self):
        compute = Mock(return_value={'metrics': {}, 'rows': []})
        for source, weight in [('dev','a'),('dev','a'),('dev','b'),('dev2','b')]:
            m = dict(model='signed',seed=101,checkpoint_sha256=weight)
            exam.cached(self.root, {'data_sha256':source}, m, compute)
        self.assertEqual(compute.call_count,3)

    def test_tied_development_constructor(self):
        from .tied_lm import TiedLM
        with patch.object(exam, 'RUNS', self.root):
            folder = self.root / 'tied64'
            folder.mkdir()
            for kind in ('tied_signed', 'tied_B'):
                net = TiedLM(kind,16,2)
                torch.save(dict(kind=kind,seed=101,width=16,depth=2,stage=4,weights=net.state_dict()),
                           folder / f'{kind}_101_s4.pt')
            models = exam.models('tied64', False)
            self.assertEqual({r['model'] for _,r in models}, {'tied_signed','tied_B'})
            for net, _ in models:
                self.assertIsInstance(net,TiedLM)
                self.assertFalse(net.training)


if __name__ == '__main__':
    unittest.main()
