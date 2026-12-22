"""Unit tests for Track 1C syntactically padded balanced speakers dataset and models."""
from __future__ import annotations

from collections import Counter
import unittest
import torch

from curriculum import padded_speakers as ps
from positive_lab import track1_padded_speakers as t1c
from positive_lab.track1_binding import verify_model_constraints


class Track1PaddedSpeakersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ds = ps.build_dataset(ps.SEED)

    def test_no_food_pair_leakage(self) -> None:
        train_set = {tuple(sorted(p)) for p in self.ds['train_pairs']}
        held_set = {tuple(sorted(p)) for p in self.ds['held_pairs']}
        self.assertEqual(len(train_set & held_set), 0)
        self.assertEqual(len(held_set), 40)

    def test_prose_only_and_nonce_isolation(self) -> None:
        qa_story_tokens = set()
        qa_answer_tokens = set()
        roles = Counter()
        for g in self.ds['train_groups']:
            for r in g:
                qa_story_tokens.update(r['prompt_ids'])
                qa_answer_tokens.update(r['answer_ids'])
                roles[r['role']] += 1
        self.assertEqual(roles['requester'], roles['declarative'])

        prose_tokens = Counter()
        for p in self.ds['prose_seqs']:
            prose_tokens.update(p['full_y'])

        # Prose-only names, nonce names, nonce foods appear in prose (>0) and NEVER in train QA.
        for tok in list(ps.PROSE_ONLY_NAMES) + list(ps.NONCE_NAMES) + list(ps.NONCE_FOODS):
            tid = ps.INDEX[tok]
            self.assertGreater(prose_tokens[tid], 0, f'{tok} missing from neutral prose')
            self.assertNotIn(tid, qa_story_tokens, f'{tok} leaked into train QA prompt')
            self.assertNotIn(tid, qa_answer_tokens, f'{tok} leaked into train QA answer')

        # OOD modifiers appear in neutral prose (>0) and NEVER in train QA prompts.
        for mod_word in ('warm', 'bright'):
            tid = ps.INDEX[mod_word]
            self.assertGreater(prose_tokens[tid], 0)
            self.assertNotIn(tid, qa_story_tokens)

    def test_all_arms_build_and_constraints(self) -> None:
        x = torch.randint(0, len(ps.VOCAB), (4, 28))
        for arm in t1c.ARMS:
            net, meta = t1c.build_arm(arm, 101)
            verify_model_constraints(net, meta['strict'], meta['semi'])
            logits = net(x)
            self.assertEqual(logits.shape, (4, 28, len(ps.VOCAB)))
            self.assertTrue(torch.isfinite(logits).all())
            if meta['strict']:
                self.assertGreaterEqual(float(logits.min()), 0.0)


if __name__ == '__main__':
    unittest.main()
