"""Check independent exit scores, prompt hygiene and development coverage."""
from collections import Counter
import unittest

from tokenizers import Tokenizer
import torch

from positive_lab import examiner as e


class ExaminerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tok = Tokenizer.from_file(str(e.TOKENIZER))
        cls.rows = e.scenarios()

    def test_fixed_suite(self):
        self.assertEqual(len(self.rows), len({r['id'] for r in self.rows}))
        self.assertEqual(Counter(r['suite'] for r in self.rows), dict(
            diagnostic=129, contrast=278, ordinary=94, question_only=46, continuation=3))
        diag = [r for r in self.rows if r['suite'] == 'diagnostic']
        self.assertEqual([r['prompt'] for r in diag],
                         [r['prompt'] for r in e.read_lines(e.DIAGNOSTICS)])
        self.assertEqual(126, sum(r['answer'] is not None for r in diag))
        for task, size in e.CONTRASTS.items():
            rows = [r for r in self.rows if r['suite'] == 'contrast' and r['task'] == task]
            self.assertEqual(sum(r['generate'] for r in rows), e.SAMPLE)
            for i in range(0, len(rows), size):
                group = rows[i:i+size]
                self.assertEqual(len({r['group'] for r in group}), 1)
                self.assertEqual(len({r['prompt'].split('\nQ:')[1] for r in group}), 1)
                for r in group:
                    self.assertEqual(r['choices'], sorted(m['answer'] for m in group))

    def test_boundary_and_target_coverage(self):
        jobs = e.prepare(self.tok, self.rows)
        self.assertEqual(len(jobs), 886)
        for i, label, prefix, target in jobs:
            row = self.rows[i]
            self.assertEqual(prefix[0], e.BOS)
            self.assertEqual(target[-1], e.EOS)
            self.assertEqual(self.tok.decode(prefix[1:]), row['prompt'])
            self.assertEqual(self.tok.decode(target[:-1]), ' ' + label + '.')
            self.assertLessEqual(len(target), e.MAX_NEW)
            self.assertLessEqual(len(prefix) + len(target) - 1, 128)

    @torch.inference_mode()
    def test_scores_equal_autoregressive_reference(self):
        rows = [self.rows[0], next(r for r in self.rows if r['task'] == 'object_kind'),
                next(r for r in self.rows if r['suite'] == 'contrast')]
        jobs = e.prepare(self.tok, rows)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(310)
            net = e.ProgressiveLM('signed', 16, 2).eval()
        results = e.score(net, rows, jobs)
        for i, label, prefix, target in jobs:
            sums, hits = [0.0, 0.0], [True, True]
            ids = prefix[:]
            for token in target:
                states, _ = net.encode(torch.tensor([ids]))
                for layer, state in enumerate(states):
                    logits = net.logits(state[:, -1])[0]
                    sums[layer] += logits.log_softmax(0)[token].item()
                    hits[layer] &= int(logits.argmax()) == token
                ids.append(token)
            for expected, observed in zip(sums, results[i]['logp'][label]):
                self.assertAlmostEqual(expected, observed, delta=1e-4)
            if label == rows[i]['answer']:
                self.assertEqual(hits, results[i]['greedy_exact'])

    def test_ties_groups_and_extraction(self):
        self.assertEqual(e.strict_choice({'gold':[1,2,3], 'alt':[2,2,2]}, 'gold'),
                         [False, False, True])
        rows = [dict(suite='contrast', task='identify_item', answer='pear',
                     group=i//2, choices=['apple','pear'], greedy_exact=[False, i == 0],
                     extractive=[True,True], forced=[i < 2, i % 2 == 0]) for i in range(4)]
        metrics = e.summarize(rows)['contrast/identify_item']
        self.assertEqual(metrics['forced'], [.5, .5])
        self.assertEqual(metrics['all_correct'], [.5, 0])
        self.assertEqual(metrics['wrong_extraction'], [1, .75])

    def test_eos_is_required_and_free_decode_uses_prompt_only(self):
        row = self.rows[0]
        prefix, target = e.encode_answer(self.tok, row['prompt'], row['answer'])

        class Scripted:
            def encode(self, x):
                return [torch.arange(x.shape[1])[None, :, None].expand(len(x), -1, -1)], []

            def logits(self, state):
                # Follow the reference through its period, then branch before EOS.
                labels = [target[min(i-len(prefix)+1, len(target)-1)] for i in state[:, 0].tolist()]
                wrong = torch.zeros(len(labels), self_vocab)
                wrong[:, e.PAD] = 1
                good = torch.zeros_like(wrong)
                good[torch.arange(len(labels)), labels] = 2
                # On layer one the model has the right words but misses EOS.
                return torch.where(torch.tensor(labels)[:, None] == e.EOS, wrong, good)

        self_vocab = self.tok.get_vocab_size()
        net = Scripted()
        result = e.score(net, [row], e.prepare(self.tok, [row]))
        self.assertEqual(result[0]['greedy_exact'], [False])
        result[0]['answer'] = 'irrelevant'
        e.complete(net, self.tok, result, max_new=len(target))
        self.assertEqual(result[0]['generated_ids'], target[:-1] + [e.PAD])
        self.assertFalse(result[0]['ended'])


if __name__ == '__main__':
    unittest.main()
