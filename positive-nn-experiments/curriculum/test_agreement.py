"""Check the complete agreement grid against the tokenizer and training text."""
from collections import Counter
import json
import re
import unittest

import numpy as np
from tokenizers import Tokenizer

from .agreement import build
from .loader import BOS, DATA


class AgreementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids, cls.nouns, cls.suffixes, cls.choices, cls.counts = build()
        cls.tokenizer = Tokenizer.from_file(str(DATA / 'tokenizer.json'))

    def test_grid(self):
        x = self.ids
        self.assertEqual(x.shape, (40, 16, 2, 6))
        self.assertEqual(x.dtype, np.int64)
        self.assertTrue((x[..., 0] == BOS).all())
        self.assertEqual(len({word for row in self.nouns for word in row}), 80)
        self.assertEqual(len(set(self.suffixes)), 16)
        self.assertFalse({s.split()[-1] for s in self.suffixes}
                         & {word for row in self.nouns for word in row})
        self.assertEqual(len(np.unique(x.reshape(-1, 6), axis=0)), 1280)
        self.assertTrue((x[..., 2] == x[:, :1, :, 2]).all())
        self.assertTrue((x[..., 3:] == x[:1, :, :1, 3:]).all())
        self.assertTrue(((x[:, :, 0] != x[:, :, 1]) == (np.arange(6) == 2)).all())
        self.assertTrue(((x[:, ::2] != x[:, 1::2]) == (np.arange(6) == 5)).all())
        for a, b in zip(self.suffixes[::2], self.suffixes[1::2]):
            self.assertEqual(b, a + ('es' if a.endswith('box') else 's'))

    def test_exact_segmentation_and_choices(self):
        self.assertEqual(self.tokenizer.token_to_id('<bos>'), BOS)
        for i, pair in enumerate(self.nouns):
            for k, word in enumerate(pair):
                bare = 'The '+word
                for j, suffix in enumerate(self.suffixes):
                    full = bare+' '+suffix
                    row = self.ids[i, j, k]
                    for text, ids in ((bare, row[1:3]), (full, row[1:])):
                        self.assertEqual(self.tokenizer.encode(text).ids, ids.tolist())
                        for verb, choice in zip((' is', ' are'), self.choices):
                            self.assertEqual(self.tokenizer.encode(text+verb).ids,
                                             ids.tolist()+[choice])

    def test_training_frequencies_and_novel_phrases(self):
        # Check normalized contiguous word sequences within each training record.
        # Ignore case and punctuation. Bare prompts are intentionally familiar.
        words = {w for pair in self.nouns for w in pair}
        pattern = re.compile(r'\bthe (?:'+'|'.join(sorted(words))+r') (?:'
                             +'|'.join(self.suffixes)+r')\b')
        normalize = re.compile('[a-z0-9]+')
        standalone = re.compile(r'(?<= )(?:'+'|'.join(sorted(words))+r')\b')
        raw, lexical = Counter(), Counter()
        for stage in range(1, 5):
            raw.update(np.fromfile(DATA / f'train_{stage}.bin', dtype='<u2').tolist())
            with (DATA / f'train_{stage}.jsonl').open(encoding='utf-8') as stream:
                for record in map(json.loads, stream):
                    text = record['text']
                    lexical.update(standalone.findall(text))
                    hit = pattern.search(' '.join(normalize.findall(text.lower())))
                    if hit:
                        self.fail(f'Training overlap in {record["id"]}: {hit[0]}')
        for i, pair in enumerate(self.nouns):
            self.assertEqual(self.counts[i], [raw[t] for t in self.ids[i, 0, :, 2]])
            for word in pair:
                self.assertGreaterEqual(lexical[word], 200)
        json.dumps(self.counts)


if __name__ == '__main__':
    unittest.main()
