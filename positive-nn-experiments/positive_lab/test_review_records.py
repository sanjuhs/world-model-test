"""Offline regression checks for the numerical claims in the public reviews."""
import json
from pathlib import Path
import unittest

from track11_review.verify import verify


class ReviewRecordsTests(unittest.TestCase):
    def test_track11_arithmetic_and_input_identity(self):
        verify()

    def test_bos_interventions_preserve_continuations(self):
        root = Path(__file__).resolve().parents[1] / 'gemini_context_v2'
        baseline = json.loads((root / 'results.json').read_text())
        replay = json.loads((root / 'bos_recheck.json').read_text())
        self.assertEqual(replay['sample']['by_window']['continuation']['windows'], 62)
        self.assertEqual(replay['sample']['total_windows'], 662)
        self.assertEqual(len(replay['checkpoints']), 15)
        for old, new in zip(baseline['checkpoints'], replay['checkpoints'], strict=True):
            self.assertEqual(new['checkpoint_sha256'], old['checkpoint_sha256'])
            for mode in ('clean', 'horizon_d4'):
                self.assertAlmostEqual(old['sample_counterfactuals'][mode]['ce_all'],
                                       new['all']['ce'][mode], places=5)
            self.assertEqual(len(new['attention_p9']), 8)
            for layer in new['attention_p9']:
                self.assertAlmostEqual(layer['mass_d9_plus'], layer['mass_bos'] + layer['mass_d9_plus_non_bos'])
                total = layer['var_content_logits'] + layer['var_bias_logits'] + 2 * layer['cov_content_bias_logits']
                self.assertAlmostEqual(layer['var_combined_logits'], total)
            losses = new['continuation']['ce']
            self.assertEqual(losses['no_bos'], losses['clean'])
            self.assertEqual(losses['horizon_d4_plus_bos'], losses['horizon_d4'])
