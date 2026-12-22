"""Independent checks for signed Q/K sharing with mixed self access."""
import json
import unittest

import torch

from . import phase15_binding_attention as attention, phase15_binding_lookup as run
from .phase0_model import position_buffers


class LookupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_shared_weights_and_mask(self):
        net = run.build()
        free = run.main.build('relu_cosine')
        self.assertEqual(net.bank_sha256, free.bank_sha256)
        self.assertEqual(run.specification(net)['parameters'], 369405)
        for k, p in net.state_dict().items():
            self.assertTrue(torch.equal(p, free.state_dict()[k]))
        prior = position_buffers(128, 4, 16, True)[0]
        for layer in net.layers:
            self.assertIs(layer.keys(), layer.q)
            self.assertFalse(hasattr(layer, 'k'))
            self.assertTrue(torch.equal(layer.bias.exp(), prior))
            self.assertFalse(layer.positive)
            self.assertEqual(layer.tied, (0,1,2,3))

    def test_attention_matches_multiplicative_prior(self):
        net = run.build()
        ids = torch.arange(39).view(3, 13)
        states, traces = net.encode(ids)
        x = net.embedding[ids]
        prior = position_buffers(13,4,16,True)[0]
        for i, layer in enumerate(net.layers):
            attn, update = attention.weights(layer, x)
            torch.testing.assert_close(update, traces[i][2], atol=1e-6, rtol=1e-5)
            self.assertTrue((attn[..., 0, 0] == 1).all())
            self.assertTrue((attn[:,1::2].diagonal(dim1=-1, dim2=-2)[:,:,1:] == 0).all())
            self.assertTrue((attn[:,::2].diagonal(dim1=-1, dim2=-2) > 0).all())
            q = (layer.norm1(x) @ layer.q).view(3,13,4,16).transpose(1,2)
            q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt()
            raw = (12. * (q @ q.transpose(-1,-2))).exp() * prior
            torch.testing.assert_close(attn, raw/raw.sum(-1, keepdim=True), atol=1e-6, rtol=1e-5)
            x = states[i]
        net.logits(x).sum().backward()
        for p in net.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())

    @unittest.skipUnless((run.OUT/'attention.json').exists(), 'No saved replay yet')
    def test_pooling_and_strict_past(self):
        data = json.loads((run.OUT/'attention.json').read_text())
        for model, stat in data['models'].items():
            self.assertEqual(stat['noninitial_tokens'], 56700)
            self.assertEqual(stat['prompts'], 2700)
            for name, g in stat['groups'].items():
                for key in ('all_layers','final_layer'):
                    heads = [h for h in stat['by_head']
                             if h['group'] == name and (key == 'all_layers' or h['layer'] == 8)]
                    self.assertEqual(g[key]['queries'], 2700 * len(heads))
                    self.assertEqual(g[key]['noninitial_positions'], 56700 * len(heads))
                    for metric in ('mean_self','query_self','query_noun','query_owner'):
                        self.assertAlmostEqual(g[key][metric], sum(h[metric] for h in heads)/len(heads))
            if model == run.KIND:
                strict_past = stat['groups']['tied_past']['all_layers']
                self.assertEqual(strict_past['mean_self'], 0.)
                self.assertEqual(strict_past['query_self'], 0.)


if __name__ == '__main__':
    unittest.main()
