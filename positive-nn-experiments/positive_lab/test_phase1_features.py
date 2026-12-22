"""Reproducibility, whole-word, matched-control and full replay checks."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import phase1_features as audit, phase1_features_core as core, phase1_features_data as data
from .phase0_model import Phase0LM


def tiny(kind):
    torch.manual_seed(8)
    net = Phase0LM('true_transformer' if kind == 'relu_signed' else kind,
                   vocab=72, dim=16, layers=8, length=12, heads=2)
    net.kind = kind
    for block in net.layers:
        block.kind = kind
    return net.eval()


class Phase1FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_pinned_train_inventory(self):
        lex = json.loads(data.FROZEN.read_text())
        self.assertEqual(data.sha(data.FROZEN), data.LEXICON_SHA)
        self.assertEqual(lex['words'], data.WORDS)
        self.assertEqual(lex['boundary'], data.PATTERN.pattern)
        self.assertEqual(len(set(lex['ids'])), 64)
        self.assertEqual(set(lex['hashes']), {'train_1.bin', 'train_1.jsonl', 'tokenizer.json'})
        self.assertEqual(set(lex['selection_documents']), set(data.PROSE))
        self.assertGreaterEqual(min(lex['train_documents'].values()), data.PER_WORD)

    def test_whole_word_and_split_rejections(self):
        text = " cat cat's cat-like cats cat_2 cat9 cat’s cat—yes, cat. Cat"
        self.assertEqual(data.PATTERN.findall(text), ['cat', 'cat', 'cat'])
        for piece in ('train_2', 'test_1', 'test_4'):
            with self.assertRaises(ValueError):
                list(data.prose(data.V2, piece))

    def test_duplicate_document_family_rejected(self):
        lex = json.loads(data.FROZEN.read_text())
        counts = [lex['train_documents'][w] for w in data.WORDS]
        fit = ([], {'docs_by_word': counts}, ({'a'}, {'b'}, {'shared'}))
        val = ([], {}, ({'x'}, {'y'}, {'shared'}))
        with (patch.object(data, 'freeze', return_value=data.LEXICON_SHA),
              patch.object(data, 'data_hashes', return_value={}),
              patch.object(data, 'examples', side_effect=[fit, val])):
            with self.assertRaisesRegex(ValueError, 'family'):
                data.dataset()

    def test_train_energy_match_accounts_for_cancellation(self):
        # The first two units cancel and the last two reinforce.
        down = torch.tensor([[1., 0.], [-1., 0.], [1., 0.], [1., 0.]])
        h = torch.tensor([[1., 1., 1., 1.], [1., .5, 1., 2.]])
        for left, right in [([0, 1], [2, 3]), ([2, 3], [0, 1])]:
            res = core.calibrate(h, down, left, right)
            e = res['energy']
            e[res['strong']] *= res['scale']**2
            self.assertAlmostEqual(e[0], e[1])
            self.assertLessEqual(res['scale'], 1.)
        self.assertEqual(core.calibrate(h[:1], down, [0, 1], [2, 3])['scale'], 0.)

    @torch.inference_mode()
    def test_propagated_edits_match_full_recomputation_for_every_arm(self):
        for kind in audit.train.KINDS:
            net = tiny(kind)
            x = torch.randint(1, 72, (4, 10))
            col = torch.tensor([0, 4, 8, 9])
            subsets = torch.rand(7, 4, 2, 64)
            before = {name: p.clone() for name, p in net.state_dict().items()}
            err = core.verify(net, x, col, subsets, core.DEPTHS)
            self.assertLess(err, 2.e-5)
            clean, edited, _, _ = core.edited_states(net, x, col, subsets)
            self.assertEqual(edited.shape, (4, 14, 16))
            self.assertGreater(float((edited[:, 0] - clean).abs().max()), 0.)
            torch.testing.assert_close(before, net.state_dict(), atol=0., rtol=0.)

    @torch.inference_mode()
    def test_training_words_excluded_by_fold(self):
        net = tiny('relu_signed')
        rows = [(torch.tensor([1, w]), w) for w in range(64)]
        changed = [(torch.tensor([1, (w if w%2 else 71)]), w) for w in range(64)]
        lex = dict(ids=list(range(64)), classes=list('ABCDEFGH'))
        tok = SimpleNamespace(decode=str)
        a, m = core.choose(net, rows, lex, tok, depths=(8,))
        b, n = core.choose(net, changed, lex, tok, depths=(8,))
        torch.testing.assert_close(a[:, 0], b[:, 0], rtol=0., atol=0.)
        self.assertEqual(m[0][:8], n[0][:8])
        self.assertFalse(torch.equal(a[:, 1], b[:, 1]))
        for row in m[0]:
            self.assertFalse(set(row['selected']) & set(row['control']))

    def test_logits_full_vocabulary_category_and_exact_word(self):
        net = SimpleNamespace(logits=lambda z: z)
        state = torch.randn(2, 2, 8, 3, 72)
        gold_index = torch.tensor([4, 42])
        ids = torch.randperm(72)[:64]
        scores = core.scores(net, state, ids, gold_index)
        lp = state.log_softmax(-1)
        for c in range(8):
            for b in range(2):
                expected = lp[b, :, c]
                torch.testing.assert_close(scores[b, :, c, :, 0], expected[:, :, ids[gold_index[b]]])
                torch.testing.assert_close(scores[b, :, c, :, 1], 100.*expected[:, :, ids[c*8:c*8+8]].exp().sum(-1))

    @torch.inference_mode()
    def test_identity_is_exact_and_deltas_use_own_class(self):
        net = tiny('semi_nonnegative')
        rows = [(torch.tensor([2, w, w//4]), w) for w in range(64)]
        lex = dict(ids=list(range(64)), classes=list('ABCDEFGH'))
        cuts, records = core.choose(net, rows, lex, SimpleNamespace(decode=str), depths=(8,))
        values = core.measure(net, rows, lex, torch.zeros_like(cuts), depths=(8,))
        self.assertEqual(values[2].abs().sum().item(), 0.)
        for w in range(64):
            values[2][w, 0, w//8, 0] = torch.tensor([.5, 1.])
        layer = core.summarize(net, values, records, depths=(8,))[0]
        self.assertEqual(layer['raw_ce'], .5)
        self.assertEqual(layer['raw_mass_pp'], 1.)
        self.assertEqual(layer['historical_ce'], .5)

    def test_complete_score_and_markdown_without_a_checkpoint(self):
        rows = [(torch.tensor([2, w, 3]), w) for w in range(64)]
        lex = dict(ids=list(range(64)), classes=list('ABCDEFGH'))
        coverage = dict(documents=64, matched_documents=64, positions=64, docs_by_word=[1]*64)
        inputs = dict(v1=lex, v2=dict(lexicon=lex, train=coverage, validation=coverage),
                      v1_validation_count=64)
        with (patch.object(audit.train, 'load', return_value=(tiny('relu_signed'), {'sha256':'fixture'})),
              patch.object(audit, 'write_json') as save, patch('builtins.print')):
            audit.score('relu_signed', -42, inputs, (rows, rows), (rows, rows))
        payload = save.call_args.args[1]
        json.dumps(payload, allow_nan=False)
        self.assertEqual(len(payload['v2']['layers']), 7)
        self.assertEqual(len(payload['v1']['layers']), 1)
        records = [dict(payload['summary'], kind=kind, seed=seed) for kind, seed in audit.CELLS]
        md = audit.markdown(inputs, records)
        self.assertIn('9 of nine', md)
        self.assertIn('Validation before', md)
        self.assertIn('Historical CE gap', md)


if __name__ == '__main__':
    unittest.main()
