"""Synthetic and train-only checks of Phase 1's binding interventions."""
import itertools
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import phase1_binding as b


class Phase1Binding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rows = list(itertools.islice(b.base.data.training(101, mixed=True), 8))
        cls.ids, cls.lengths, cls.y = next(b.base.pack(rows))

    def test_init_only_matches_permanent_tie_and_all_other_tensors(self):
        new, tied = b.build('qk_init'), b.track.build('qk_only')
        original = b.track.build('nonneg_asym')
        self.assertEqual(b.qk_deltas(new), [0.]*8)
        self.assertEqual(b.specification('qk_init', new)['initial_logit_max_error'], 0.)
        for key, val in original.state_dict().items():
            if not key.endswith('.free_k'):
                self.assertTrue(torch.equal(val, new.state_dict()[key]))
        for layer in new.layers:
            self.assertNotEqual(layer.k.data_ptr(), layer.q.data_ptr())
        with torch.no_grad():
            self.assertTrue(torch.equal(tied(self.ids), new(self.ids)))

    def test_all_eight_keys_receive_independent_gradients(self):
        new = b.build('qk_init')
        loss, answer, aux, n = b.objective(new, self.ids, self.lengths, self.y, 0)
        self.assertTrue(torch.equal(loss, answer))
        self.assertEqual((float(aux), n), (0., 0))
        loss.backward()
        for layer in new.layers:
            self.assertGreater(float((layer.q.grad-layer.free_k.grad).norm()), 0.)

    def test_semi_original_initialization_and_answer_loss(self):
        net = b.build('semi_prompt')
        spec = b.specification('semi_prompt', net)
        self.assertEqual(spec['initial_sha256'], spec['reference_spec']['initial_sha256'])
        self.assertEqual(spec['prompt_weight'], .25)
        ref = b.track.build('semi_nonnegative')
        with torch.no_grad():
            loss, answer, aux, n = b.objective(net, self.ids, self.lengths, self.y, b.AUX)
            logits = b.base.predict(ref, self.ids, self.lengths)
            self.assertTrue(torch.equal(answer, F.cross_entropy(logits, self.y)))
            self.assertEqual(n, sum(int(m)-1 for m in self.lengths))
            torch.testing.assert_close(loss, answer + .25*aux)
            # Causal, unpadded, one-example-at-a-time reconstruction.
            replay = []
            for x, size in zip(self.ids, self.lengths):
                out = ref(x[None, :size-1])[0]
                replay.append(F.cross_entropy(out, x[1:size], reduction='none'))
            torch.testing.assert_close(aux, torch.cat(replay).mean())

    def test_padding_and_answer_labels_cannot_affect_prompt_loss(self):
        net = b.build('semi_prompt')
        padded = self.ids.clone()
        mask = torch.arange(self.ids.shape[1])[None, :] >= self.lengths[:, None]
        self.assertTrue(mask.any())
        padded[mask] = 10
        with torch.no_grad():
            a = b.objective(net, self.ids, self.lengths, self.y, b.AUX)
            c = b.objective(net, padded, self.lengths, self.y, b.AUX)
            d = b.objective(net, padded, self.lengths, self.y + 1, b.AUX)
            self.assertTrue(torch.equal(a[0], c[0]))
            self.assertTrue(torch.equal(a[2], d[2]))
            self.assertFalse(torch.equal(a[1], d[1]))

    def test_changed_source_or_initialization_is_rejected(self):
        with patch.object(b, 'REF_HASH', 'bad'):
            with self.assertRaises(ValueError):
                b.reference_rows()
        net = b.build('qk_init')
        with torch.no_grad():
            net.layers[4].free_k[0, 0] += .1
        with self.assertRaises(ValueError):
            b.specification('qk_init', net)
        with self.assertRaises(ValueError):
            b.load('semi_prompt', 1000)


if __name__ == '__main__':
    unittest.main()
