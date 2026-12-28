"""Guard against accidental test-set tuning in synthetic Track 9 and 10 runs."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from positive_lab import track9_test_exam as exam


class TestSyntheticEvaluationProtocol(unittest.TestCase):
    def test_invalid_grids_fail_before_data_access(self):
        with patch.object(exam, 'resolve_device') as resolve:
            for doses, alphas in (
                ([0, 2, 4], [0, 1]), ([0, 2], [0, 1, 2]), ([0], [0, 1]),
                ([2], [0, 1]), ([0, 2], [1]), ([0, 2], [0, float('nan')]),
                ([0, 2], [0, float('inf')]), ([0, -2], [0, 1]), ([0, 2], [0, 0]),
                ([0, 2.5], [0, 1]),
            ):
                with self.subTest(doses=doses, alphas=alphas), self.assertRaises(ValueError):
                    exam.run_sealed_exam([], doses, alphas)
            with self.assertRaises(ValueError):
                exam.run_sealed_exam([], [0, 2], [0, 1], random_seeds=0)
            with self.assertRaises(ValueError):
                exam.run_sealed_exam([], [0, 2], [0, 1], split='train')
            resolve.assert_not_called()

    def test_mode_reflects_actual_choices(self):
        mode = exam._selection_mode
        self.assertEqual(mode('test', [0, 2], [0, 1], 1, False), 'fixed_test')
        self.assertEqual(mode('test', [0, 2], [0, 1], 1, True), 'fixed_test')
        self.assertEqual(mode('test', [0, 2], [0, 1, 2], 1, True), 'exploratory_test_sweep')
        self.assertEqual(mode('val', [0, 2], [0, 1], 1, False), 'fixed_validation')
        self.assertEqual(mode('val', [0, 2, 4], [0, 1], 1, False), 'validation_sweep')

    def test_cli_requires_explicit_test_settings(self):
        for args in ([], ['--doses', '0,2'], ['--doses', '0,2,4', '--alphas', '0,1']):
            with self.subTest(args=args), patch.object(sys, 'argv', ['exam', *args]), \
                    redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit):
                exam.main()
            self.assertIn('--split val', error.getvalue())

    def test_cli_defaults_keep_validation_and_exploration_separate(self):
        with tempfile.TemporaryDirectory() as d, patch.object(exam, 'run_sealed_exam') as run:
            filename, name = exam.T10_CHAMPIONS[0]
            (Path(d) / filename).touch()
            base = ['exam', '--suite', 'track10', '--only', name, '--scale-dir', d]
            for flags, split, dirname in (
                (['--doses', '0,2', '--alphas', '0,1'], 'test', 'balanced_test'),
                (['--split', 'val'], 'val', 'balanced_val'),
                (['--exploratory-sweep'], 'test', 'balanced_exploratory_test'),
            ):
                with patch.object(sys, 'argv', base + flags):
                    exam.main()
                args, kwargs = run.call_args
                self.assertEqual(kwargs['split'], split)
                self.assertEqual(kwargs['exploratory_sweep'], '--exploratory-sweep' in flags)
                self.assertEqual(kwargs['out_dir'], exam.T10_OUT.with_name(dirname))
                if dirname == 'balanced_test':
                    self.assertEqual((args[1], args[2]), ([0, 2], [0, 1]))
                else:
                    self.assertEqual(args[1], [0, 32, 64, 128, 256, 512, 1024])
                    self.assertEqual(args[2], [0, 0.5, 1, 2, 4])


if __name__ == '__main__':
    unittest.main()
