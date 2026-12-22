"""Signed binding controls. Replay checks apply when results are present."""
import json
import unittest

import torch
from torch.nn import functional as F

from . import phase15_binding as train
from . import phase15_binding_supplement as extra


class SignedBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.ids = torch.arange(26).reshape(2, 13)

    def test_signed_relu_matches_manual_rope_reference(self):
        net = train.build('relu_signed')
        original = train.track.build('true_transformer')
        self.assertEqual(train.track.fingerprint(net.state_dict()),
                         train.track.fingerprint(original.state_dict()))
        states, traces = net.encode(self.ids)
        for layer, state, (h, _, _, _, u, z) in zip(net.layers, states, traces):
            self.assertTrue(torch.equal(h, F.relu(z)))
            self.assertTrue(torch.equal(state, u + h @ layer.down))
        before = net.layers[0].down.detach().clone()
        self.assertTrue((before < 0).any())
        net.constrain()
        self.assertTrue(torch.equal(before, net.layers[0].down))
        self.assertTrue(torch.equal(original.encode(self.ids)[1][0][2], traces[0][2]))

    def test_common_bank_and_shared_key_derivatives(self):
        a, b, c = map(train.build, train.KINDS)
        self.assertEqual({m.bank_sha256 for m in (a,b,c)}, {a.bank_sha256})
        self.assertEqual(train.track.fingerprint(b.state_dict()), a.bank_sha256)
        delta = sum(p.numel() for p in b.parameters()) - sum(p.numel() for p in c.parameters())
        self.assertEqual(delta, 8*64*32)
        for key, p in c.state_dict().items():
            if not key.endswith('.k'):
                self.assertTrue(torch.equal(p, a.state_dict()[key]))
        for i, layer in enumerate(c.layers):
            self.assertEqual(layer.tied, ((0,3), (1,2))[i % 2])
            self.assertEqual(layer.k.shape, (64, 32))
            for j, k in enumerate(layer.keys().chunk(4, 1)):
                w = layer.q if j in layer.tied else a.layers[i].k
                self.assertTrue(torch.equal(k, w.chunk(4, 1)[j]))
            layer.keys().sum().backward()
            self.assertTrue((layer.k.grad == 1).all())
            for j, g in enumerate(layer.q.grad.chunk(4, 1)):
                self.assertTrue((g == int(j in layer.tied)).all())

    def test_cosine_against_explicit_formula(self):
        for name in train.KINDS[1:]:
            net = train.build(name)
            layer = net.layers[0]
            x = net.embedding[self.ids]
            v = layer.norm1(x)
            def heads(w):
                return (v @ w).view(2,13,4,16).transpose(1, 2)

            q, k = heads(layer.q), heads(layer.keys())
            dot = q @ k.transpose(-2, -1)
            norms = ((q.square().sum(-1, keepdim=True) + 1e-6).sqrt() *
                     (k.square().sum(-1).unsqueeze(-2) + 1e-6).sqrt())
            idx = torch.arange(13)
            d = idx[:, None] - idx[None, :]
            slope = torch.tensor([2.**(-1 - i*7./3.) for i in range(4)])
            scores = 12.*dot/norms - slope[:, None, None] * d
            attn = scores.masked_fill(d < 0, -torch.inf).softmax(-1)
            expected = (attn @ heads(layer.v)).transpose(1, 2).reshape(2,13,64) @ layer.o
            net.pos0.fill_(float('nan'))
            net.pos1.fill_(float('nan'))
            traces = net.encode(self.ids)[1]
            torch.testing.assert_close(expected, traces[0][2], atol=1e-7, rtol=1e-5)
            self.assertTrue(torch.isfinite(traces[-1][3]).all())

    def test_supplement_only_switches_tied_pairs(self):
        net = extra.build()
        base = train.build('relu_cosine')
        paired = train.build('relu_hybrid')
        self.assertEqual(net.bank_sha256, paired.bank_sha256)
        self.assertEqual(extra.specification(net)['parameters'], 385789)
        for key, p in net.state_dict().items():
            if not key.endswith('.k'):
                self.assertTrue(torch.equal(p, paired.state_dict()[key]))
        for i, layer in enumerate(net.layers):
            self.assertEqual(layer.tied, (1,2))
            for j, k in enumerate(layer.keys().chunk(4, dim=1)):
                source = layer.q if j in (1,2) else base.layers[i].k
                self.assertTrue(torch.equal(k, source.chunk(4, dim=1)[j]))
            self.assertTrue(torch.equal(layer.bias, paired.layers[i].bias))
            if i % 2:
                self.assertTrue(torch.equal(layer.keys(), paired.layers[i].keys()))

    def test_causality_and_gradients(self):
        for kind in train.KINDS:
            net = train.build(kind)
            baseline = net(self.ids)
            revised = self.ids.clone()
            revised[:, 7:] += 2
            self.assertTrue(torch.equal(baseline[:, :7], net(revised)[:, :7]))
            baseline.sum().backward()
            for p in net.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())

    @unittest.skipUnless((train.OUT/'results.json').exists(), 'No saved report yet')
    def test_archived_schedule_and_validation(self):
        report = json.loads((train.OUT/'results.json').read_text())
        self.assertTrue(report['complete'])
        self.assertEqual([r['kind'] for r in report['results']], list(train.KINDS))
        archived = json.loads((train.track.OUT/'results.json').read_text())
        ref = next(r for r in archived['results'] if r['kind'] == 'true_transformer')
        self.assertEqual(report['hashes'], ref['final']['hashes'])
        for r in report['results'] + report['supplemental']:
            self.assertEqual(r['spec']['bank_sha256'], ref['spec']['initial_sha256'])
            for key in ('seed', 'shape', 'batch', 'steps', 'warmup', 'peak_lr', 'row_sha256'):
                self.assertEqual(r['spec'][key], ref['spec'][key])
            self.assertEqual(r['binding_pass'], r['final']['scenes'] >= 361)
            records = []
            for label, step in (('half', 1561), ('final', 3122)):
                kind = r['kind']
                path = extra.path(step) if kind == extra.KIND else train.path(kind, step)
                record = json.loads(path.with_suffix('.json').read_text())
                self.assertEqual(record['sha256'], r[label]['checkpoint_sha256'])
                self.assertEqual(record['sha256'], train.base.digest(path))
                self.assertEqual(record['history'][-1]['step'], step)
                self.assertEqual(record['input_tokens'], 2097576 * (step // 1561))
                self.assertEqual(sum(i['examples_in_interval'] for i in record['history']),
                                 99900 * (step // 1561))
                for item in record['history']:
                    self.assertEqual(item['lr'], train.track.learning_rate(item['step']))
                self.assertEqual(r[label]['n_scenes'], 450)
                self.assertEqual(r[label]['prompts'], 2700)
                records.append(record['history'])
            self.assertEqual(records[0], records[1][:len(records[0])])


if __name__ == '__main__':
    unittest.main()
