"""Independent tokenizer and training-text checks for all four crossed grids."""
from collections import Counter
import json
import re
import unittest

import numpy as np
from tokenizers import Tokenizer

from . import agreement, number_transfer as nt
from .loader import BOS, DATA


class NumberTransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original, cls.old_nouns, cls.old_suffixes, cls.old_choices, _ = agreement.build()
        cls.fresh, cls.nouns, cls.suffixes, cls.choices, cls.counts = nt.build()
        cls.all_nouns = cls.old_nouns + cls.nouns
        cls.all_suffixes = cls.old_suffixes + cls.suffixes
        cls.ids = nt.grid(cls.all_nouns, cls.all_suffixes)

    def test_disjoint_grids(self):
        subjects = [word for pair in self.all_nouns for word in pair]
        locations = [s.split()[-1] for s in self.all_suffixes]
        self.assertEqual(len(set(subjects + locations)), 128+26)
        self.assertEqual(self.fresh.shape, (24, 10, 2, 6))
        self.assertEqual(self.ids.dtype, np.int64)
        self.assertEqual(self.ids.shape, (64, 26, 2, 6))
        np.testing.assert_array_equal(self.ids[:40, :16], self.original)
        np.testing.assert_array_equal(self.ids[40:, 16:], self.fresh)
        np.testing.assert_array_equal(self.ids[40:, :16], nt.grid(self.nouns, self.old_suffixes))
        np.testing.assert_array_equal(self.ids[:40, 16:], nt.grid(self.old_nouns, self.suffixes))
        self.assertEqual(len(np.unique(self.ids.reshape(-1, 6), axis=0)), 3328)
        self.assertTrue((self.ids[..., 0] == BOS).all())
        self.assertTrue(((self.ids[:, :, 0] != self.ids[:, :, 1]) == (np.arange(6) == 2)).all())
        self.assertTrue(((self.ids[:, ::2] != self.ids[:, 1::2]) == (np.arange(6) == 5)).all())
        self.assertTrue((self.ids[..., 3:] == self.ids[:1, :, :1, 3:]).all())
        for sg, pl in zip(self.suffixes[::2], self.suffixes[1::2]):
            self.assertEqual(pl, sg + ('es' if sg.endswith('bush') else 's'))

    def test_all_continuations(self):
        self.assertEqual(self.old_choices, self.choices)
        tokenizer = Tokenizer.from_file(str(DATA / 'tokenizer.json'))
        for i, forms in enumerate(self.all_nouns):
            for k, word in enumerate(forms):
                bare = 'The '+word
                bare_ids = self.ids[i, 0, k, 1:3].tolist()
                for verb, choice in zip((' is', ' are'), self.choices):
                    self.assertEqual(tokenizer.encode(bare+verb).ids, bare_ids+[choice])
                    for j, suffix in enumerate(self.all_suffixes):
                        expected = self.ids[i, j, k, 1:].tolist()+[choice]
                        self.assertEqual(tokenizer.encode(bare+' '+suffix+verb).ids, expected)

    def test_training_counts_and_prefix_novelty(self):
        # Per-record, case- and punctuation-insensitive comparison. The
        # lookahead also catches starts nested in another candidate phrase.
        words = [word for pair in self.all_nouns for word in pair]
        pattern = re.compile(r'(?=\b(the (?:'+'|'.join(words)+r') (?:'
                             +'|'.join(self.all_suffixes)+r')\b))')
        normalize = re.compile('[a-z0-9]+')
        fresh = [w for pair in self.nouns for w in pair] + [s.split()[-1] for s in self.suffixes]
        standalone = re.compile(r'(?<= )(?:'+'|'.join(fresh)+r')\b')
        raw, lexical = Counter(), Counter()
        for stage in range(1, 5):
            raw.update(np.fromfile(DATA / f'train_{stage}.bin', dtype='<u2').tolist())
            with (DATA / f'train_{stage}.jsonl').open(encoding='utf-8') as stream:
                for record in map(json.loads, stream):
                    text = record['text']
                    lexical.update(standalone.findall(text))
                    hit = pattern.search(' '.join(normalize.findall(text.lower())))
                    if hit:
                        self.fail(f'Training overlap in {record["id"]}: {hit[1]}')
        for i, pair in enumerate(self.nouns):
            self.assertEqual(self.counts[i], [raw[t] for t in self.fresh[i, 0, :, 2]])
        self.assertTrue(all(lexical[w] >= 59 for w in fresh))
        json.dumps(self.counts)


if __name__ == '__main__':
    unittest.main()
