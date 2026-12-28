"""Track 11 reproducibility checks. All inputs and checkpoints are temporary."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer, models

from . import track11_eval as ev
from . import track11_train as tr
from . import track11_state as state
from .track11_real_arch import TIERS


class Track11ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.data = self.root / 'corpus'
        self.data.mkdir()
        self.enterContext(patch.dict(TIERS, tiny=dict(d_model=32, layers=8, heads=2, dff_cr_b=64)))
        tok = self.data / 'tokenizer.json'
        Tokenizer(models.WordLevel({str(n): n for n in range(32)})).save(str(tok))
        slices = ['stage1_easy', *ev.ALL_DOMAINS, 'stage3_reasoning']
        shards = {}
        rng = np.random.default_rng(2026)
        for split in ('train', 'val', 'test'):
            for sl in slices:
                key = f'{split}_{sl}'
                data = rng.integers(32, size=33, dtype='<u2').tobytes()
                (self.data / f'{key}.bin').write_bytes(data)
                shards[key] = dict(tokens=33, sha256=hashlib.sha256(data).hexdigest())
        self.manifest = dict(vocab_size=32, tokenizer=tok.name, tokenizer_sha256=hashlib.sha256(tok.read_bytes()).hexdigest(),
                             slices=slices, shards=shards)
        self.manifest_file = self.data / 'manifest.json'
        self.manifest_file.write_text(json.dumps(self.manifest))
        self.config = dict(arm='t11_cleanrail2_hybrid_boltz_tiny', device='cpu', steps=12,
                           batch_size=2, grad_accum=2, seq_s1=8, seq_s2=16, eval_every=2,
                           log_every=1, corpus_dir=self.data, cr_preset='v24c')

    def test_windows_replay_across_hash_seeds_and_batch_shapes(self):
        code = ('from positive_lab.track11_train import evaluation_starts; '
                'print(evaluation_starts(1100020, 512, 128))')
        expected = sorted(random.Random(31415).sample(range(0, 1100020 - 512, 512), 128))
        for seed in ('42', '987'):
            actual = subprocess.check_output(
                [sys.executable, '-B', '-c', code], text=True, cwd=Path(__file__).resolve().parents[1],
                env=dict(os.environ, PYTHONHASHSEED=seed))
            self.assertEqual(json.loads(actual), expected)
        _, _, pool, _ = tr.load_verified_corpus(self.data)
        for batch_size in (1, 3, 4):
            batches = list(pool.evaluation_batches('general_edu', batch_size, 8, 128, torch.device('cpu')))
            x, y = (torch.cat(items) for items in zip(*batches))
            self.assertEqual(x.shape, (4, 8))  # Cap at the number of complete windows.
            self.assertEqual(y.flatten().tolist(), pool.arrays['general_edu'][1:].tolist())

    def test_shards_and_tokenizer_are_checked_before_sampling(self):
        (self.data / 'test_general_edu.bin').unlink()  # Validation must not require the test split.
        _, train, _, ident = tr.load_verified_corpus(self.data)
        self.assertTrue(ident['tokenizer_manifest_verified'])
        for sl, length in [('missing', 8), ('general_edu', 33)]:
            with self.assertRaisesRegex(ValueError, 'Missing or short'):
                train.sample_batch({sl: 1, 'stage1_easy': 1}, 1, length, random.Random(7), torch.device('cpu'))
        del self.manifest['tokenizer_sha256']
        self.manifest_file.write_text(json.dumps(self.manifest))
        self.assertFalse(tr.load_verified_corpus(self.data)[3]['tokenizer_manifest_verified'])
        self.manifest['tokenizer_sha256'] = 'wrong'
        self.manifest_file.write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, 'Tokenizer'):
            tr.load_verified_corpus(self.data)
        del self.manifest['tokenizer_sha256']
        self.manifest_file.write_text(json.dumps(self.manifest))
        shard = self.data / 'val_general_edu.bin'
        shard.write_bytes(bytes(66))
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            tr.load_verified_corpus(self.data)
        shard.unlink()
        with self.assertRaises(FileNotFoundError):
            tr.load_verified_corpus(self.data)

    def test_eval_rejects_test_sweeps_nonfinite_losses_and_overwrites(self):
        for doses, sae in (([8, 16], False), ([8], True), (None, False)):
            with self.assertRaisesRegex(ValueError, 'one positive dose'):
                ev.evaluate_t11(self.root / 'absent.pt', self.data, split='test', doses=doses, run_sae_rmu=sae)
        for x in (math.nan, math.inf, -math.inf):
            with self.assertRaisesRegex(ValueError, 'Non-finite'):
                tr.perplexity(x)
        trained = tr.train_t11(**{**self.config, 'steps': 1}, out_dir=self.root)
        output = self.root / 'report.json'
        args = dict(ckpt_path=Path(trained['ckpt']), corpus_dir=self.data, split='test', doses=[2],
                    batch_size=2, seq_len=8, eval_batches=2, random_seeds=1, device='cpu', out_path=output)
        result = ev.evaluate_t11(**args)
        self.assertIsNone(result['zero_leakage'])
        self.assertEqual(result['protocol']['selection'], 'fixed')
        self.assertTrue(result['protocol']['checkpoint_corpus_verified'])
        self.assertEqual(result['protocol']['checkpoint_sha256'], hashlib.sha256(args['ckpt_path'].read_bytes()).hexdigest())
        for sl, rows in result['windows'].items():
            self.assertEqual(rows['starts'], [0, 8, 16, 24])
            self.assertAlmostEqual(math.exp(np.mean(rows['nll'])), result['ppls'][sl], places=3)
        for dom, report in result['gating'].items():
            self.assertAlmostEqual(math.log(result['ppls'][dom]), report['base_domain_nll'], places=3)
            self.assertEqual(set(report['best']['delta_controls']), set(ev.ALL_DOMAINS) - {dom})
            self.assertEqual(len(report['ranked_layer_unit']), 2)
            for sl, changes in report['best']['delta_by_window'].items():
                self.assertEqual(len(changes), len(result['windows'][sl]['starts']))
                expected = (report['best']['delta_domain'] if sl == dom
                            else report['best']['delta_controls'][sl])
                self.assertAlmostEqual(float(np.mean(changes)), expected, places=4)
        with self.assertRaises(FileExistsError):
            ev.evaluate_t11(**args)

    def test_resume_before_both_growth_steps_and_compare_global_batches(self):
        # Growth happens on steps 3 and 5. Interrupt once before each transition.
        baseline = self.root / 'baseline'
        partial = self.root / 'partial'
        draws = []
        sample = tr.MemmapSlicePool.sample_batch

        def trace(pool, *args):
            x, y = sample(pool, *args)
            draws.append((x.tolist(), y.tolist()))
            return x, y

        def stop_after_save(*args):
            state.save_resume(*args)
            raise InterruptedError

        with patch.object(tr.MemmapSlicePool, 'sample_batch', trace):
            control = tr.train_t11(**self.config, out_dir=baseline)
            reference = draws.copy()
            draws.clear()
            resume = None
            for step in (2, 4):
                with patch.object(tr, 'save_resume', stop_after_save), self.assertRaises(InterruptedError):
                    tr.train_t11(**self.config, out_dir=partial, save_every=2, resume_from=resume)
                resume, = partial.glob('*.resume.pt')
                saved = torch.load(resume, map_location='cpu', weights_only=True)
                self.assertEqual(saved['progress']['step'], step)
                self.assertEqual(saved['progress']['active_layers'], 4 if step == 2 else 6)
                self.assertTrue(saved['optimizer']['state'])
                self.assertIn('scaler', saved)
                self.assertEqual(draws, reference[:step])
            with self.assertRaisesRegex(ValueError, 'Resume configuration'):
                tr.train_t11(**self.config, out_dir=partial, resume_from=resume, lr=0.2)
            resumed = tr.train_t11(**self.config, out_dir=partial, resume_from=resume, save_every=2)
            self.assertEqual(draws, reference)
            draws.clear()
            tr.train_t11(**{**self.config, 'batch_size': 4, 'grad_accum': 1}, out_dir=self.root / 'repartitioned')
            self.assertEqual(draws, reference)
        for field in ('validation_history', 'tokens_seen', 'val_ppl', 'skipped_updates'):
            self.assertEqual(control[field], resumed[field])
        for row, expected in zip(resumed['history'], control['history'], strict=True):
            for k in ('loss', 'active_layers', 'lr', 'stage', 'grad_norm', 'mlp_gate_cap_fraction'):
                self.assertEqual(row[k], expected[k])
        def weights(report):
            return torch.load(report['ckpt'], map_location='cpu', weights_only=True)['weights']
        torch.testing.assert_close(weights(resumed), weights(control), rtol=0, atol=0)

    def test_nonfinite_update_and_failed_save(self):
        target = self.root / 'state.pt'
        state.atomic_save(target, {'step': 1})
        with patch.object(torch, 'save', side_effect=OSError), self.assertRaises(OSError):
            state.atomic_save(target, {'step': 2}, replace=True)
        self.assertEqual(torch.load(target, weights_only=True)['step'], 1)
        self.assertFalse(list(self.root.glob('*.part')))
        with patch.object(torch.nn.utils, 'clip_grad_norm_', side_effect=[math.inf, 1.0]):
            result = tr.train_t11(**{**self.config, 'steps': 2}, out_dir=self.root)
        self.assertEqual(result['skipped_updates'][0]['step'], 1)
        self.assertEqual(result['meta']['optimizer_updates'], 1)
        self.assertIsNone(result['history'][0]['grad_norm'])


if __name__ == '__main__':
    unittest.main()
