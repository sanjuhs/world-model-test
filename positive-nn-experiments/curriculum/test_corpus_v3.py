"""Integrity and shortcut audit unit tests for corpus_v3."""
from __future__ import annotations

import json
import unittest
import numpy as np
from tokenizers import Tokenizer

from curriculum import corpus_v3 as c3


class CorpusV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads((c3.DATA / 'manifest.json').read_text())
        cls.audit = json.loads((c3.OUT / 'audit_report.json').read_text())
        cls.tok = Tokenizer.from_file(str(c3.DATA / 'tokenizer.json'))

    def test_vocab_and_audit_invariants(self) -> None:
        self.assertEqual(self.tok.get_vocab_size(), c3.VOCAB)
        self.assertEqual(self.audit['prompt_overlap'], {'train_val': 0, 'train_test': 0, 'val_test': 0})
        train_text = {r['text'] for r, _ in c3.load_stage_records('train')}
        for split in ('val', 'test'):
            matches = [r for r, _ in c3.load_stage_records(split) if r['text'] in train_text]
            self.assertEqual(self.audit['exact_text_matches']['train_' + split], len(matches))
            self.assertFalse(any(r['prompt'] for r in matches))
        self.assertEqual(self.audit['binding_first_entity_whole_families'], 0)
        self.assertEqual(self.audit['belief_surface_violations'], 0)
        self.assertEqual(self.audit['belief_majority_whole_families'], 0)
        self.assertEqual(self.audit['cognitive_core_nonce_train_val_overlap'], 0)
        self.assertEqual(self.audit['prose_only_name_leaks_in_binding_qa'], 0)
        roles = self.audit['binding_train_roles']
        ratio = roles['requester'] / (roles['requester'] + roles['declarative'])
        self.assertAlmostEqual(ratio, 0.5, delta=0.02)

    def test_binary_jsonl_roundtrip_and_max_len(self) -> None:
        for split in ('val', 'test'):
            for stage in (1, 2, 3, 4):
                arr = np.fromfile(c3.DATA / f'{split}_{stage}.bin', dtype='<u2')
                with (c3.DATA / f'{split}_{stage}.jsonl').open() as f:
                    rows = [json.loads(line) for line in f]
                self.assertEqual(sum(r['tokens'] for r in rows), len(arr))
                for r in rows[:20]:
                    ids = arr[r['offset']:r['offset'] + r['tokens']]
                    self.assertLessEqual(len(ids), c3.MAX_SEQ)
                    self.assertEqual(int(ids[-1]), c3.EOS)
                    if r['prompt']:
                        self.assertIsNotNone(r['answer_start_tok'])
                        self.assertGreater(r['answer_start_tok'], 0)
                        self.assertLess(r['answer_start_tok'], len(ids) - 1)


if __name__ == '__main__':
    unittest.main()
