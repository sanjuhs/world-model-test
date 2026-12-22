"""Synthetic scene checks and training-only padding checks for Phase 0."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

import torch
from torch.nn import functional as F

from . import phase0_binding as b


class Echo(torch.nn.Module):
    """Predict the last nonpadding ID if the caller picks the correct state."""
    kind = 'nonneg_asym'

    def encode(self, ids):
        return [ids[..., None]], []

    def logits(self, state):
        return F.one_hot(state.squeeze(-1), len(b.data.VOCAB)).float()


class Phase0BindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_scene_requires_six_answers_across_batch_boundaries(self):
        rows = [((5,)*(i % 3+1) + (i+1,), 2 if i == 5 else i+1) for i in range(12)]
        for size in (1, 5, 7, 12):
            scores = b.evaluate(Echo(), b.pack(rows, size), 3)
            self.assertEqual(scores, dict(n_scenes=2, scenes=1, correct=11, prompts=12))

    def test_validation_never_uses_generator_default_split(self):
        with patch.object(b.data, 'EVAL_SCENES', 1), patch.object(b.data, 'heldout') as gen:
            gen.side_effect = lambda n, **kw: {
                f: [((1, 2), 3)]*(2*n) for f in b.data.FRAMES}
            batches, _ = b.validation()
        self.assertEqual(gen.call_args_list, [call(n, mixed=True, split='val') for n in (2, 3, 4)])
        self.assertEqual(len(batches['3']['brief'][0][2]), 6)

    def test_stream_identity_binds_order_and_answers(self):
        rows = [((1, 2), 3), ((5, 4), 6)]
        self.assertNotEqual(b.row_hash(rows), b.row_hash(reversed(rows)))
        self.assertNotEqual(b.row_hash(rows), b.row_hash([rows[0], ((5, 4), 7)]))
        with patch.object(b.data, 'training', return_value=rows):
            with self.assertRaisesRegex(ValueError, 'budget'):
                b.training(101)

    def test_query_and_order_contrasts(self):
        from .phase0_binding_errors import contrasts, cycle_owners, intervention
        story = ('Ada held the apple .', 'Mia picked up the pear .', 'Jo lifted the orange .')
        owners = ('Ada', 'Mia', 'Jo')
        objects = [b.data.INDEX[w] for w in ('apple', 'pear', 'orange')]
        rows = [(b.data.encode(' '.join(order) + ' item handled by ' + owner), obj)
                for order in (story, story[::-1]) for owner, obj in zip(owners, objects)]

        def scores(answers):
            return F.one_hot(torch.tensor(answers), len(b.data.VOCAB)).float()

        perfect = contrasts(rows, scores(objects*2))
        self.assertEqual(perfect['scenes']['count'], 1)
        self.assertEqual(perfect['changed_with_query']['count'], 6)
        self.assertEqual(perfect['changed_with_reversal']['count'], 0)
        first = contrasts(rows, scores([objects[0]]*3 + [objects[2]]*3))
        self.assertEqual(first['prompts']['count'], 2)
        self.assertEqual(first['same_answer_all_three']['count'], 2)
        self.assertEqual(first['selection'][0]['count'], 6)
        self.assertEqual(first['changed_with_reversal']['count'], 3)
        self.assertEqual(first['accuracy_by_target_slot'][0]['rate'], 1.)
        self.assertEqual(first['mean_query_tv'], 0.)
        self.assertEqual(first['errors']['by_distance']['4']['count'], 2)
        self.assertEqual(first['errors']['by_name']['Mia']['count'], 2)
        self.assertEqual(first['errors']['scenes_by_mistakes'][4], 1)
        self.assertEqual(first['errors']['missed_multiple']['rate'], 1.)
        self.assertIsNone(perfect['errors']['missed_once']['rate'])
        outside = contrasts(rows, scores([b.data.INDEX['book']]*6))
        self.assertEqual(outside['candidate']['count'], 0)
        self.assertEqual(outside['selection'][-1]['count'], 6)
        changed = cycle_owners(rows)
        for (x, y), (z, new_y) in zip(rows, changed):
            self.assertEqual(x[-1], z[-1])
            self.assertCountEqual(x, z)
            self.assertNotEqual(y, new_y)
        new_scores = scores([y for _, y in changed])
        self.assertEqual(contrasts(changed, new_scores)['scenes']['count'], 1)
        tracked = intervention(rows, scores(objects*2), changed, new_scores)
        self.assertEqual(tracked['scenes_before_and_after']['count'], 1)
        constant = intervention(rows, scores(objects*2), changed, scores(objects*2))
        self.assertEqual(constant['correct_before_and_after']['count'], 0)

    def test_padded_prompts_match_individual_and_one_update(self):
        from .phase0_model import Phase0LM
        rows = list(itertools.islice(b.data.training(101, mixed=True), 6))
        ids, lengths, y = next(b.pack(rows))
        self.assertGreater(len(set(lengths.tolist())), 1)
        for kind in b.KINDS:
            with self.subTest(kind=kind):
                torch.manual_seed(101)
                net = Phase0LM(kind, len(b.data.VOCAB), **b.SHAPE).eval()
                with torch.no_grad():
                    logits = b.predict(net, ids, lengths)
                    for i, length in enumerate(lengths):
                        state = net.encode(ids[i:i+1, :length])[0][-1]
                        direct = net.logits(state[:, -1])
                        torch.testing.assert_close(logits[i], direct[0], atol=3e-5, rtol=2e-5)
                with patch('builtins.print'):
                    history = b.fit(net, [(ids, lengths, y)])
                self.assertEqual(history[-1]['step'], 1)
                self.assertEqual(b.evaluate(net, b.pack(rows), 3)['n_scenes'], 1)

    def test_reject_changed_score_checkpoint_or_source(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(b, 'OUT', Path(tmp)):
            spec = b.specification('nonneg_cp', 101)
            primary = dict(scenes=0, n_scenes=450, prompts=2700, correct=450)
            rec = dict(spec, scores={'3': {'brief': primary}}, primary=0.,
                       history=[dict(step=spec['steps'])])
            pt = b.OUT/'nonneg_cp_101.pt'
            torch.save(dict(record=rec, weights={}), pt)
            record = dict(rec, sha256=b.digest(pt))
            path = pt.with_suffix('.json')
            path.write_text(json.dumps(record))
            self.assertEqual(b.verified_record('nonneg_cp', 101), record)
            for changed in ({'primary': .99}, {'model_sha256': 'changed'}, {'split': 'test'}):
                path.write_text(json.dumps(dict(record, **changed)))
                with self.assertRaises(ValueError):
                    b.verified_record('nonneg_cp', 101)
            path.write_text(json.dumps(record))
            pt.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                b.verified_record('nonneg_cp', 101)


if __name__ == '__main__':
    unittest.main()
