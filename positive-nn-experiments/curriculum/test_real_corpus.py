"""Offline Track 11 corpus provenance, split and failure tests."""
import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from . import real_corpus as rc

TOKENIZER = Path(__file__).resolve().parents[1] / 'track11_review/tokenizer_32k.json'


def document(topic, split):
    for n in range(10000):
        text = f'{topic} {n}. ' + 'A short passage from the class reading. ' * 8
        if rc._doc_split(text) == split:
            return text
    raise AssertionError(f'Missing {split} fixture')


class BuilderTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'out'
        splits = ('train', 'val', 'test')
        self.easy = [document('Story', sp) for sp in splits]
        self.edu = [document(topic, sp) for sp in splits for topic in
                    ('History', 'patient biopsy physician', 'aircraft airfoil cockpit',
                     'telescope quasar galaxy', 'equation theorem integral')]
        self.gsm = {'train': [document('Question', sp) for sp in splits],
                    'test': [document('Official', 'train')]}
        self.enterContext(patch.object(rc, '_stream_tinystories', return_value=self.easy))
        self.enterContext(patch.object(rc, '_stream_gsm8k', side_effect=self.gsm.get))
        self.stream = self.enterContext(patch.object(rc, '_stream_fineweb_edu', return_value=self.edu))

    def build(self):
        return rc.build_real_corpus(out_dir=self.root, tokenizer_path=TOKENIZER)

    def test_artifacts_are_indexed_and_preserved(self):
        self.root.mkdir()
        self.easy.append(self.easy[0])
        info = self.build()
        self.assertEqual(info, json.loads((self.root / 'manifest.json').read_text()))
        self.assertEqual(info['source_revisions'], rc.REVISIONS)
        self.assertEqual(info['tokenizer_sha256'], hashlib.sha256(TOKENIZER.read_bytes()).hexdigest())
        self.assertEqual(info['casefold_whitespace_repeats']['train'], 1)
        self.assertEqual(len(info['shards']), 18)
        for name, spec in info['shards'].items():
            data, index = self.root / spec['path'], self.root / spec['index']
            self.assertEqual(spec['sha256'], rc._sha(data))
            self.assertEqual(spec['index_sha256'], rc._sha(index))
            ids = np.fromfile(data, dtype='<u2')
            self.assertEqual(spec['tokens'], len(ids))
            rows = [json.loads(line) for line in index.read_text().splitlines()]
            self.assertEqual(len(rows), spec['docs'])
            offset = 0
            for row in rows:
                self.assertEqual(row['offset'], offset)
                offset += row['tokens']
                self.assertEqual(ids[offset - 1], 2)
            self.assertEqual(offset, len(ids))
            if name.endswith('reasoning'):
                split = name.split('_')[0]
                self.assertEqual(rows[0]['source'], 'gsm8k/' + ('test' if split == 'test' else 'train'))
                self.assertEqual(len(rows), 3 if split == 'train' else 2)
        with self.assertRaises(FileExistsError):
            self.build()

    def test_normalized_repeats_do_not_cross_splits(self):
        # The official train rows include one with hash bucket 98/99.
        held = self.gsm['train'][2]
        self.easy.append(held)
        info = self.build()
        self.assertEqual(info['cross_split_excluded']['train'], 1)
        self.assertEqual(info['shards']['train_stage3_reasoning']['docs'], 2)

    def test_conflicting_official_test_fails_without_partial_output(self):
        self.gsm['test'].append(self.gsm['train'][0].upper())
        with self.assertRaisesRegex(ValueError, 'GSM8K test collision'):
            self.build()
        self.assertFalse(self.root.exists())

    def test_empty_or_failed_stream_does_not_publish(self):
        self.stream.return_value = []
        with self.assertRaisesRegex(ValueError, 'Empty shard'):
            self.build()
        self.stream.side_effect = OSError('interrupted')
        with self.assertRaises(OSError):
            self.build()
        self.assertEqual(list(self.root.parent.iterdir()), [])

    def test_tokenizer_source_mix_is_required(self):
        with self.assertRaisesRegex(ValueError, 'Insufficient eligible TinyStories'):
            rc.build_real_corpus(out_dir=self.root, tok_sample_docs=8)
        self.stream.assert_not_called()
