"""Read-only parity checks for the layer explorer's model and reference bundles."""
import base64
import json
import unittest
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer
import torch

from curriculum import agreement, number_transfer
from positive_lab import lesson_eval, number_lessons, progression
from . import layer_export as export


class LayerExportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blocked = AssertionError('Export must not compute model outputs')
        model = progression.ProgressiveLM
        with (patch.object(model, 'encode', side_effect=blocked),
              patch.object(model, 'logits', side_effect=blocked),
              patch.object(model, 'forward', side_effect=blocked),
              patch.object(lesson_eval, 'verify', wraps=lesson_eval.verify) as verify,
              patch.object(number_lessons, 'inputs', wraps=number_lessons.inputs) as cohort):
            cls.pack, cls.expected = export.build()
            verify.assert_called_once_with()
            cohort.assert_called_once_with()

    def test_public_fields_and_order(self):
        self.assertEqual(set(self.pack), {'models', 'vocab', 'nouns', 'suffixes', 'choices', 'prompts'})
        order = [(s, p) for s in (101, 202, 303) for p in ('before', 'after')]
        models = self.pack['models']
        self.assertEqual([(m['seed'], m['period']) for m in models], order)
        for model in models:
            self.assertEqual(set(model), {'seed', 'period', 'weights', 'temperature'})
            self.assertIsInstance(model['temperature'], float)
        self.assertEqual(np.shape(self.expected), (6, 64, 26, 2, 5))
        json.dumps(self.pack, allow_nan=False)
        json.dumps(self.expected, allow_nan=False)

    def test_wire_bytes_against_saved_tensors(self):
        """Rebuild the raw byte stream from checkpoints independently of the exporter."""
        for packed in self.pack['models']:
            seed = packed['seed']
            if packed['period'] == 'before':
                path = progression.RUNS / 'growing64' / f'B_{seed}_s4.pt'
            else:
                path = progression.RUNS / 'number_lessons' / f'B_{seed}_trained.pt'
            saved = torch.load(path, map_location='cpu', weights_only=True)['weights']
            self.assertEqual(saved['temperature'].item(), packed['temperature'])
            wire = base64.b64decode(packed['weights'], validate=True)
            self.assertEqual(len(wire), 788480*4)
            names = ['embedding', 'read']
            for layer in range(8):
                names.extend(f'layers.{layer}.{n}' for n in ('q', 'k', 'v', 'o', 'up', 'down', 'bias'))
            offset = 0
            for name in names:
                raw = saved[name].numpy().astype('<f4', copy=False).tobytes(order='C')
                self.assertTrue(wire[offset:offset+len(raw)] == raw,
                                f'Wrong bytes at {offset} in {path.name}, {name}')
                offset += len(raw)
            self.assertEqual(offset, len(wire))

    def test_vocabulary_and_prompts(self):
        tok = Tokenizer.from_file(str(progression.DATA / 'tokenizer.json'))
        self.assertEqual(self.pack['vocab'],
                         [tok.decode([i], skip_special_tokens=False) for i in range(4096)])
        self.assertEqual([self.pack['vocab'][i] for i in self.pack['choices']], [' is', ' are'])
        _, n0, s0, _, _ = agreement.build()
        _, n1, s1, _, _ = number_transfer.build()
        self.assertEqual(self.pack['nouns'], [list(pair) for pair in n0+n1])
        self.assertEqual(self.pack['suffixes'], s0+s1)
        np.testing.assert_array_equal(self.pack['prompts'], number_transfer.grid(n0+n1, s0+s1))

    def test_archived_reference_quadrants(self):
        for packed, expected in zip(self.pack['models'], self.expected, strict=True):
            path = lesson_eval.OUT / f"B_{packed['seed']}_trained.npz"
            prefix = packed['period'] + '_'
            ref = np.asarray(expected)
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(ref[:40, :16], data[prefix+'known'])
                np.testing.assert_array_equal(ref[:40, 16:], data[prefix+'new_places'])
                np.testing.assert_array_equal(ref[40:, :16], data[prefix+'new_subjects'])
                np.testing.assert_array_equal(ref[40:, 16:], data[prefix+'both_new'])


if __name__ == '__main__':
    unittest.main()
