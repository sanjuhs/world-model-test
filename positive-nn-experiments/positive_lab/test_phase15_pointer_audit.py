"""Independent checks for the balanced speaker probe. No fitting or test split."""
from collections import Counter, defaultdict
import json
import re
import unittest

import torch
from tokenizers import Tokenizer

from . import phase15_balanced as balanced, phase15_pointer as pointer


class SpeakerDataAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batches, cls.counts, cls.probes, cls.meta = balanced.stream()
        cls.tok = Tokenizer.from_file(str(balanced.t.DATA/'tokenizer.json'))

    def test_shift_budget_and_counts(self):
        counts = torch.zeros_like(self.counts)
        sizes = Counter()
        self.assertEqual(len(self.batches), 3000)
        for x, y in self.batches:
            self.assertEqual(len(x), 18)
            mask = y != -100
            sizes.update(mask.sum(1).tolist())
            self.assertTrue((x[:, 0] == 2).all())
            self.assertTrue(torch.equal(x[:, 1:][mask[:, 1:]], y[:, :-1][mask[:, 1:]]))
            self.assertTrue(torch.equal(mask[:, 1:], mask[:, :-1] & (y[:, :-1] != 3)))
            self.assertTrue(((y == 3).sum(1) == 1).all())
            counts += torch.bincount(y[mask], minlength=len(counts))
        self.assertTrue(torch.equal(counts, self.counts))
        self.assertEqual(sizes, {25: 48000, 12: 6000})
        self.assertEqual(counts.sum().item(), 1272000)

    def _parse(self, text):
        """Derive the speaker by matching the queried food, independent of row order."""
        story, question, answer = text.split('\n')
        q = re.fullmatch(r'Q: Who wanted (\w+)\?', question)[1]
        statements = re.findall(r'(\w+) (asked for|wanted) (\w+)\.', story)
        self.assertEqual({v for _, v, _ in statements}, {'asked for', 'wanted'})
        names = tuple(sorted(n for n, _, _ in statements))
        foods = tuple(sorted(f for _, _, f in statements))
        self.assertEqual(len(set(names)), 2)
        self.assertEqual(len(set(foods)), 2)
        selected, = [n for n, _, f in statements if f == q]
        self.assertEqual(answer, f'A: {selected}.')
        return (names, foods), (q, selected)

    def test_group_balance_isolation_and_matched_probes(self):
        train = set()
        held = set(map(tuple, self.meta['held_pairs']))
        qa_names = set()
        prose_names = set()
        groups = defaultdict(set)
        for _, y in self.batches:
            for seq in y.tolist():
                if -100 in seq:
                    seq = seq[:seq.index(-100)]
                if len(seq) == 12:
                    text = self.tok.decode(seq)
                    m = re.fullmatch(r'One day, (\w+) and (\w+) went to the park\.', text)
                    self.assertIsNotNone(m)
                    prose_names.update(m.groups())
                    continue
                train.add(tuple(seq))
                (names, foods), key = self._parse(self.tok.decode(seq))
                qa_names.update(names)
                self.assertNotIn(foods, held)
                groups[names, foods].add(key)
        familiar, new = (set(self.meta[k]) for k in ('familiar', 'other'))
        self.assertFalse(familiar & new)
        self.assertEqual(qa_names, familiar)
        self.assertEqual(prose_names, familiar | new)
        self.assertEqual((len(train), len(groups)), (48000, 12000))
        self.assertEqual({len(items) for items in groups.values()}, {4})
        self.assertEqual(len({foods for names, foods in groups}), 150)
        for label, allowed in [('familiar', familiar), ('new_labels', new)]:
            jobs = self.probes[label]
            self.assertEqual(len(jobs), 4800)
            seen = set()
            for start in range(0, len(jobs), 8):
                combinations = set()
                keys = set()
                for j in range(start, start+8, 2):
                    (x, right), (alt_x, wrong) = jobs[j:j+2]
                    self.assertEqual(x, alt_x)
                    self.assertEqual(x[0], 2)
                    self.assertEqual(len(right), 3)
                    self.assertEqual(right[1:], wrong[1:])
                    self.assertEqual(right[-1], 3)
                    self.assertNotEqual(right[0], wrong[0])
                    self.assertNotIn(tuple(x[1:] + right), train)
                    self.assertNotIn(tuple(x[1:] + wrong), train)
                    (names, foods), key = self._parse(self.tok.decode(x + right))
                    self.assertIn(foods, held)
                    self.assertTrue(set(names) <= allowed)
                    self.assertEqual({self.tok.decode([s[0]]).strip() for s in (right, wrong)}, set(names))
                    combinations.add((names, foods))
                    keys.add(key)
                self.assertEqual(len(combinations), 1)
                self.assertEqual(len(keys), 4)
                seen.update(combinations)
            self.assertEqual(len(seen), 600)
            self.assertEqual({foods for names, foods in seen}, held)
        for (x, _), (y, _) in zip(*self.probes.values(), strict=True):
            self.assertEqual(len(x), len(y))
            self.assertEqual(sum(u != v for u, v in zip(x, y)), 2)


class PointerAudit(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[2, 6, 4, 6, 8, 4, 7, 5, 6, 4, 9, 5, 6, 4, 3],
                               [2, 6, 6, 6, 7, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(973)
            self.head = pointer.Head(True)
            with torch.no_grad():
                self.head.kernel.uniform_(-0.8, 0.8)
            self.h = torch.randn(*self.x.shape, 64)
            self.base = torch.randn(*self.x.shape, 12).softmax(-1)

    def test_literal_local_matching(self):
        """Compute the sum term by term, including both boundaries of the filter."""
        kernel = self.head.kernel[0, 0].tolist()
        out = pointer.match_scores(self.x, self.head.kernel)
        expected = torch.zeros_like(out)
        for b, ids in enumerate(self.x.tolist()):
            for i in range(len(ids)):
                for k in range(len(ids)):
                    expected[b, i, k] = sum(
                        kernel[7-r][6+d] for r in range(8) for d in range(-6, 7)
                        if 0 <= k+d < i-r and ids[i-r] == ids[k+d])
        torch.testing.assert_close(out, expected, atol=5e-6, rtol=5e-6)

    def test_causality_under_futures_and_truncation(self):
        x, h, p = self.x, self.h, self.base
        for ablate in (True, False):
            full = pointer.distribution(self.head, x, h, p, ablate)
            _, att = self.head(x, h, ablate)
            self.assertEqual(att.triu(1).count_nonzero().item(), 0)
            for stop in range(1, x.shape[1]+1):
                # Simultaneously change future token identity, equality and contextual key states.
                xx, hh, pp = x.clone(), h.clone(), p.clone()
                xx[:, stop:] = 6
                hh[:, stop:] *= -9
                pp[:, stop:] = p[:, stop:].flip(-1)
                edited = pointer.distribution(self.head, xx, hh, pp, ablate)
                prefix = pointer.distribution(self.head, x[:, :stop], h[:, :stop], p[:, :stop], ablate)
                for actual in (edited[:, :stop], prefix):
                    torch.testing.assert_close(actual, full[:, :stop], rtol=1e-5, atol=1e-6)

    def test_following_key_has_no_gradient_from_future(self):
        x, h = self.x, self.h.requires_grad_()
        p = pointer.distribution(self.head, x, h, self.base)
        for step in (0, 3, 6, 13):
            grad, = torch.autograd.grad(p[0, step, 6], h, retain_graph=True)
            self.assertGreater(grad[0, :step+1].abs().sum().item(), 0)
            self.assertEqual(grad[0, step+1:].count_nonzero().item(), 0)
            self.assertEqual(grad[1].count_nonzero().item(), 0)

    def test_duplicate_mass_and_masked_objective(self):
        x, h, base = self.x, self.h, self.base
        gate, a = self.head(x, h)
        # Dense one-hot aggregation gives an independent reference for repeated words.
        expected = (1-gate)*base + gate*(a @ torch.nn.functional.one_hot(x, 12).float())
        actual = pointer.distribution(self.head, x, h, base)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual.sum(-1), torch.ones_like(gate[:, :, 0]))
        y = torch.full_like(x, -100)
        y[:, :-1] = x[:, 1:]
        y[1, 5:] = -100
        gold = base.gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        loss = pointer.gold_loss(self.head, x, h, gold, y)
        valid = y != -100
        row, col = valid.nonzero(as_tuple=True)
        reference = -expected[row, col, y[valid]].log().mean()
        torch.testing.assert_close(loss, reference)
        params = list(self.head.parameters())
        for g, r in zip(torch.autograd.grad(loss, params), torch.autograd.grad(reference, params), strict=True):
            self.assertTrue(torch.isfinite(g).all() and g.abs().max() > 0)
            torch.testing.assert_close(g, r, rtol=1e-4, atol=1e-6)

    def test_frozen_decoder_and_ablation(self):
        net = balanced.initialize(2, torch.arange(4096)).requires_grad_(False).eval()
        x = self.x
        h, base = pointer.frozen(net, x)
        p = pointer.distribution(self.head, x, h, base)
        plain = pointer.distribution(self.head, x, h, base, ablate=True)
        self.assertFalse(torch.allclose(plain, p))
        with torch.no_grad():
            self.head.kernel.zero_()
        torch.testing.assert_close(pointer.distribution(self.head, x, h, base), plain)
        for stop in (1, 5, 12):
            prefix = x[:, :stop]
            state, probs = pointer.frozen(net, prefix)
            torch.testing.assert_close(state, h[:, :stop], rtol=2e-5, atol=3e-6)
            torch.testing.assert_close(probs, base[:, :stop], rtol=3e-5, atol=1e-6)


def _suffixes(net, heads, x, incremental):
    """Use only the last query in incremental mode. No future input positions exist."""
    state = net.encode(x)[0][-1]
    h = net.norm(state)
    n = 1 if incremental else 3
    base = net.logits(state[:, -n:]).double().softmax(-1)
    result = {'frozen': base}
    for arm in ('pointer', 'matches', 'ablated'):
        m = heads['matches' if arm == 'ablated' else arm]
        if incremental:
            q = m.query(h[:, -1:])
            first, after = m.key(h).chunk(2, -1)
            # Every key except the final key has a visible following token.
            sim = q @ first.transpose(1, 2)
            sim[:, :, :-1] += q @ after[:, 1:].transpose(1, 2)
            sim *= 0.25
            if arm == 'matches':
                # Explicit multiplication on the final row's receptive field avoids
                # any roundoff from optimized convolution across multiple rows.
                eq = (x[:, :, None] == x[:, None, :]).tril(-1)[:, -8:]
                windows = torch.nn.functional.pad(eq.float(), (6, 6)).unfold(2, 13, 1)
                sim += (windows * m.kernel[0, 0, :, None, :]).sum((1, 3)).unsqueeze(1)
            att = sim.softmax(-1)
            gate = m.gate(h[:, -1:]).sigmoid()
        else:
            gate, att = m(x, h, arm == 'ablated')
            gate, att = gate[:, -n:], att[:, -n:]
        p = base * (1-gate.double())
        result[arm] = p.scatter_add(2, x[:, None, :].expand_as(att), gate.double()*att.double())
    return result


@torch.no_grad()
def replay():
    """Read the saved eight-layer decoder and heads. Recheck every probe without training."""
    out = balanced.OUT
    _, counts, probes, meta = balanced.stream()
    net = balanced.initialize(8, counts).eval()
    ref = torch.load(out/'depth_8.pt', weights_only=True, map_location='cpu')
    net.load_state_dict(ref['weights'])
    heads = pointer.new_heads()
    saved = torch.load(out/'copy.pt', weights_only=True, map_location='cpu')
    scored = json.loads((out/'copy.json').read_text())
    if (ref['identity']['data'] != meta or saved['identity'] != scored['identity']
            or saved['identity']['reference'] != balanced.t.digest(out/'depth_8.pt')
            or scored['sha256'] != balanced.t.digest(out/'copy.pt')):
        raise ValueError('Reference, training data or readout provenance differs')
    for name, m in heads.items():
        m.load_state_dict(saved[name])
        m.eval()
    for label, jobs in probes.items():
        records = defaultdict(list)
        max_diff = defaultdict(float)
        tokens = choices = 0
        for start in range(0, len(jobs), 48):
            batch = jobs[start:start+48]
            x = torch.tensor([prefix + suffix[:-1] for prefix, suffix in batch])
            y = torch.tensor([suffix for _, suffix in batch])
            full = _suffixes(net, heads, x, False)
            live = [_suffixes(net, heads, x[:, :j].contiguous(), True)
                    for j in range(x.size(1)-2, x.size(1)+1)]
            for name, ref_p in full.items():
                p = torch.cat([item[name] for item in live], 1)
                max_diff[name] = max(max_diff[name], (p-ref_p).abs().max().item())
                torch.testing.assert_close(p, ref_p, rtol=1e-5, atol=5e-6)
                torch.testing.assert_close(p.argmax(-1), ref_p.argmax(-1))
                lp, lp_ref = [v.gather(2, y.unsqueeze(2)).squeeze(-1).log().sum(1)
                              for v in (p, ref_p)]
                torch.testing.assert_close(lp[::2] > lp[1::2], lp_ref[::2] > lp_ref[1::2])
                exact = (p.argmax(-1) == y).all(1)
                records[name].extend(zip(lp.tolist(), exact.tolist()))
                tokens += y.numel()
                choices += len(y)//2
        if {k: balanced.scores(v) for k, v in records.items()} != scored['results'][label]:
            raise ValueError(f'Incremental outcomes differ on {label}')
        print(label, tokens, 'token decisions and', choices, 'pairwise choices matched.')
        print('Maximum absolute probability changes', dict(max_diff), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    replay()
