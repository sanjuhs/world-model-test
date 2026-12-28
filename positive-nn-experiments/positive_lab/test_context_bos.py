"""Regression checks for the frozen context audit, using tiny synthetic records."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from curriculum.loader import BOS, EOS, windows
from gemini_context_v2 import analyze_context as audit
from .progression import ProgressiveLM


class ContextBOSTests(unittest.TestCase):
    def setUp(self):
        # The second window has nine overlap tokens and three scored targets.
        ids = np.array([*range(10, 24), EOS], dtype="<u2")
        first, continuation = windows(ids, "lm", 12)
        self.assertEqual(first[0][0], BOS)
        self.assertEqual(continuation[0][0], 12)
        rows = [("toy", i, "lm", *pair) for i, pair in enumerate((first, continuation) * 2, 1)]
        self.batches = audit._batch_windows(rows, list(range(4)))
        self.x = self.batches[0][1]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(101)
            self.net = ProgressiveLM("C", 8, 1).eval()

    @torch.inference_mode()
    def test_bos_masks_only_change_initial_windows(self):
        def attention(mode):
            _, details = audit.encode_with_intervention(self.net, self.x, mode=mode, return_details=True)
            a = details[0]["a"]
            torch.testing.assert_close(a.sum(-1), torch.ones_like(a[..., 0]))
            return a

        clean, masked = attention("clean"), attention("no_bos")
        torch.testing.assert_close(masked[1], clean[1], rtol=0, atol=0)
        self.assertTrue((masked[0, :, :2, 0] == 1).all())  # No other legal key.
        self.assertTrue((masked[0, :, 2:, 0] == 0).all())
        self.assertTrue((clean[0, :, 2:, 0] > 0).all())
        recent, plus = attention("horizon_d4"), attention("horizon_d4_plus_bos")
        torch.testing.assert_close(plus[1], recent[1], rtol=0, atol=0)
        self.assertTrue((recent[:, :, 5:, 0] == 0).all())
        self.assertTrue((plus[0, :, 5:, 0] > 0).all())
        self.assertTrue((plus[0, :, -1, 1:-5] == 0).all())
        for a, b in (("clean", "no_bos"), ("horizon_d4", "horizon_d4_plus_bos")):
            ce = [audit.run_sample_counterfactual(self.net, self.batches, {}, mode=m)["ce_by_window"]
                  for m in (a, b)]
            self.assertEqual(ce[0]["continuation"], ce[1]["continuation"])

    @torch.inference_mode()
    def test_bos_mass_and_distance_include_continuation_key_zero(self):
        self.net.layers[0].q.zero_()  # Uniform attention over legal keys.
        self.assertEqual(audit._window_counts(self.batches), {
            "initial": dict(windows=2, targets=24, p9_targets=6),
            "continuation": dict(windows=2, targets=6, p9_targets=6),
        })
        audit_result = audit.run_sample_mechanistic_audit(self.net, self.batches)
        layer = audit_result["layers"][0]
        first, continuation = (layer["attn_p9_by_window"][k] for k in ("initial", "continuation"))
        first_bos = np.mean([1 / p for p in (9, 10, 11)])
        self.assertAlmostEqual(first["mass_bos"], first_bos)
        self.assertEqual(continuation["mass_bos"], 0)
        self.assertAlmostEqual(layer["attn_p9_mean"]["mass_bos"], first_bos / 2)
        self.assertAlmostEqual(layer["attn_all_p1_mean"]["mass_bos"], sum(1/p for p in range(1, 12)) / 14)
        self.assertAlmostEqual(first["mass_d9_plus_non_bos"], first["mass_d9_plus"] - first_bos)
        self.assertEqual(continuation["mass_d9_plus_non_bos"], continuation["mass_d9_plus"])
        self.assertAlmostEqual(first["mean_dist_non_bos"], 5.0)
        self.assertAlmostEqual(continuation["mean_dist_non_bos"], 5.5)

    @torch.inference_mode()
    def test_combined_variance_matches_direct_row_calculation(self):
        self.net.layers[0].bias.copy_(torch.arange(128) / 10)
        layer = audit.run_sample_mechanistic_audit(self.net, self.batches)["layers"][0]
        _, details = audit.encode_with_intervention(self.net, self.x, return_details=True)
        logits = details[0]["content_scores"].double() + details[0]["bias_scores"].double()
        for h, stats in enumerate(layer["heads_p9"]):
            direct = torch.stack([logits[:, h, p, :p].var(dim=-1, unbiased=False) for p in (9, 10, 11)])
            self.assertAlmostEqual(stats["var_combined_logits"], direct.mean().item())
            self.assertIn("content_scale_proxy", stats)
            self.assertNotIn("content_var_share", stats)

    def test_existing_output_rejected_before_any_scoring(self):
        self.assertNotEqual(audit.DEFAULT_OUTPUT.name, "results.json")
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "results.json"
            target.write_text("archived")
            with patch.object(sys, "argv", ["audit", "--out", str(target)]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    audit.main()
            self.assertEqual(target.read_text(), "archived")


if __name__ == "__main__":
    unittest.main()
