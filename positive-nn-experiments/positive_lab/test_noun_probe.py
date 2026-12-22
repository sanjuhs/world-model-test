import unittest

import numpy as np
import torch
from tokenizers import Tokenizer

from . import noun_probe as probe


class NounProbeTests(unittest.TestCase):
    def test_prompt_layout(self):
        labels, words = probe.lexicon()
        self.assertEqual(len(labels), 8)
        tok = Tokenizer.from_file(str(probe.p.DATA / "tokenizer.json"))
        prompts, codes = probe.make_prompts(words, tok)
        self.assertEqual(prompts.shape, (4, 64, 9))
        for frame in prompts:
            self.assertTrue(np.array_equal(frame[:, 4].numpy(), codes))
            self.assertTrue(torch.equal(frame[:, 5:], frame[:1, 5:].expand(64, 4)))
            self.assertTrue(torch.equal(frame[:, :4], frame[:1, :4].expand(64, 4)))

    def test_class_and_chance(self):
        x = np.repeat(np.eye(8)[:, None, :], 8, axis=1)
        self.assertEqual(probe.evaluate(x, x)["accuracy"], 1)
        z = np.zeros_like(x)
        for adjust in (True, False):
            result = probe.evaluate(z, z, adjust=adjust)
            self.assertEqual(result["accuracy"], .125)
            self.assertEqual(result["ties"], 64)
        self.assertEqual(probe.evaluate(x, np.roll(x, 1, axis=0))["accuracy"], 0)

    def test_exclusion(self):
        rng = np.random.default_rng(9183)
        ref, q = rng.normal(size=(2, 8, 8, 64))
        for adjust in (True, False):
            copy = ref.copy()
            copy[:, 2] += 1e4
            np.testing.assert_allclose(probe.fold_scores(ref, q, 2, adjust=adjust),
                                       probe.fold_scores(copy, q, 2, adjust=adjust))
        altered = q.copy()
        altered[:, 3:] += 1e4
        np.testing.assert_allclose(probe.fold_scores(ref, q, 2),
                                   probe.fold_scores(ref, altered, 2))

    def test_frequency_crosscheck(self):
        labels, words = probe.lexicon()
        tok = Tokenizer.from_file(str(probe.p.DATA / "tokenizer.json"))
        _, codes = probe.make_prompts(words, tok)
        import json
        manifest = json.loads((probe.p.DATA / "manifest.json").read_text())
        counts, freq = probe.baselines(codes, manifest)
        self.assertEqual(len(counts), 64)
        self.assertEqual(freq[-1]["total"]["accuracy"], 7/64)
        self.assertEqual(freq[-1]["by_stage"]["accuracy"], 19/64)

    def test_early_blocks_match(self):
        with torch.random.fork_rng(devices=[]):
            for arm in probe.ARMS:
                torch.manual_seed(101)
                base = probe.p.ProgressiveLM(arm, 64, 2).eval()
                full, _ = probe.load(arm, 101, 0, {}, {})
                for key, val in base.state_dict().items():
                    if key != "gain":
                        self.assertTrue(torch.equal(val, full.state_dict()[key]))
