import unittest

import numpy as np
import torch

from . import owner_steering as s


class OwnerSteeringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_sparse_key_and_displacement(self):
        key = torch.arange(48, dtype=torch.float32)[:,None].expand(48,62)
        for k in (4,8):
            vectors = s.directions(key,k)
            self.assertEqual(vectors.shape,(20,48))
            self.assertTrue(torch.all(vectors[:,:48-k] == 0))
            self.assertTrue(torch.all(vectors[:,48-k:] > 0))
            torch.testing.assert_close(vectors.norm(dim=-1),torch.ones(20))
            torch.testing.assert_close(vectors.roll(24,-1).norm(dim=-1),torch.ones(20))
            torch.testing.assert_close(s.directions(-key,k), -vectors)
        with self.assertRaises(ValueError):
            s.directions(key,49)
        with self.assertRaises(ValueError):
            s.directions(key*0,8)

    def test_clean_and_direct_parity(self):
        pair = s.scenes.cases()[0]
        batch = s.inputs([pair])
        ids, lens, asked, target, absent = batch
        self.assertTrue(torch.equal(asked[0], asked[1]))
        for arm in ("positive_sentence", "signed_sentence"):
            net = s.scope.create(arm,989).eval()
            pred, delta, audit = s.run_model(net, batch)
            self.assertEqual(pred.shape, (9,1,2))
            self.assertEqual(delta["clean"],0.)
            self.assertTrue(delta["boost"] > 0.)
            self.assertEqual(bool(audit),net.positive)
            edit = s.queries(net, asked, target, absent)
            torch.testing.assert_close(edit[:,0], edit[:,1])
            torch.testing.assert_close(edit[2:].norm(dim=-1), torch.ones(7,2))
            self.assertEqual(len(ids),2)
            self.assertEqual(lens[0],lens[1])

    def test_denominator_keeps_clean_errors(self):
        gold = np.array([[1,1],[2,2],[3,3],[4,4]])
        wanted = np.array([[2,3],[3,4],[4,5],[5,6]])
        guesses = np.stack([wanted]*len(s.EDITS))
        guesses[0] = gold
        guesses[0,0,0] = 2
        guesses[2,-1,-1] = 4
        m = s.metrics(guesses,gold,wanted)
        self.assertEqual(m["boost"]["redirect"],2)
        self.assertEqual(m["boost"]["target_answers"],7)
        self.assertEqual(m["direct"]["redirect"],3)
        self.assertEqual(m["clean"]["retained"],3)
        self.assertFalse(s.passes(m,4))

    def test_cutoffs(self):
        def score(main,ctrl):
            return s.passes({"boost":{"redirect":main},"rotate":{"redirect":ctrl}},500)
        self.assertTrue(score(450,200))
        self.assertFalse(score(449,180))
        self.assertFalse(score(450,201))
