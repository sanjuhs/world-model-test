"""Synthetic likelihood and split controls. No checkpoint inference."""
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import mixture as m


class MixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_previous_split_and_provenance(self):
        with patch.object(m.fe,'unlock',side_effect=AssertionError('No network loading')):
            context, _, halves, refs = m.sources()
        self.assertEqual(len(refs),19)
        self.assertEqual(set(halves),{'fit','score'})
        for part,n,record_hash in (
            ('fit',128931,'6e30cf1dc22e726835bcff073b40aa1f5ea0d8042de2a76c2258ce1c83473715'),
            ('score',127903,'a7e3d549511baa5d1de36ddd69e0006487b2c568b39cdac502b56aa0d09c817d')):
            self.assertEqual(context['calibration']['split'][part]['record_sha256'],record_hash)
            self.assertEqual(sum(int((y!=m.cal.loader.IGNORE).sum()) for x,y,lm in halves[part]),n)

    def test_arithmetic_interpolation_and_boundaries(self):
        a,b = np.log(np.array([[.1,.9],[.9,.1]]))
        mixed = m.interpolate(a,b,.25)
        np.testing.assert_allclose(np.exp(mixed),[.3,.7])
        self.assertIs(m.interpolate(a,b,0.),a)
        self.assertIs(m.interpolate(a,b,1.),b)
        self.assertEqual(m.select(a,b)['alpha'],.5)
        self.assertEqual(m.select(a,a)['alpha'],0.)
        self.assertEqual(m.select(a,a-.1)['alpha'],0.)
        self.assertEqual(m.select(a-.1,a)['alpha'],1.)
        self.assertTrue(np.isfinite(m.interpolate(a-1000,b-1000,.2)).all())

    def test_bigram_table_and_argmax_tie(self):
        x = torch.tensor([[2,4,4],[2,5,0]])
        y = torch.tensor([[4,4,3],[5,3,-100]])
        counts = m.fe.Counts([(x,y)],vocab=6)
        probs = m.bigram_table(counts,1.5)
        expected = (counts.pairs + m.fe.PRIOR*counts.uni)**(1/1.5)
        np.testing.assert_allclose(probs.numpy(),expected/expected.sum(1,keepdims=True))
        table = torch.tensor([[.75,.25],[.25,.75]],dtype=torch.float64)
        copy = table.clone()
        previous = torch.tensor([1,0])
        logp = table.log()
        for alpha,answer in ((0.,[1,0]),(.5,[0,0]),(1.,[0,1])):
            self.assertEqual(m.top_choice(table,previous,logp,alpha).tolist(),answer)
        self.assertTrue(torch.equal(table,copy))
        self.assertTrue(torch.equal(logp,copy.log()))

    def test_scoring_cannot_select_alpha(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('constant',torch.tensor([2.,0.]))
            def encode(self, x):
                return [self.constant.expand(*x.shape,2)],None
            def logits(self, x):
                return x

        def batch(target):
            return [(torch.tensor([[0,1]]),torch.tensor([[target,target]]),torch.tensor([True,False]))]
        table = torch.tensor([[.1,.9],[.1,.9]],dtype=torch.float64)
        net = Model()
        results = []
        for target in (0,1):
            data = {'fit':batch(0),'score':batch(target)}
            pos = {k:m.positions(batches,table) for k,batches in data.items()}
            results.append(m.measure(net,data,pos,table,dict(model={},fit={'selected':1.})))
        self.assertEqual(results[0]['fit'],results[1]['fit'])
        self.assertEqual(results[0]['fit']['alpha'],1.)
        self.assertEqual(results[0]['mixture']['all']['accuracy'],1.)
        self.assertEqual(results[1]['mixture']['all']['accuracy'],0.)
        self.assertGreater(results[1]['mixture']['all']['ce'],-math.log(.9))

    def test_domain_weighting_and_count_guards(self):
        result = m.metrics(np.array([-1.,-3.,-5.]),np.array([True,False,True]),np.array([True,False,False]))
        expected = dict(tokens=3,prose=1,exercises=2)
        m.check_metrics(result,expected)
        self.assertEqual(result['all']['ce'],3.)
        self.assertEqual(result['exercises']['ce'],4.)
        self.assertAlmostEqual(result['all']['ppl'],math.exp(3.))
        bad = json.loads(json.dumps(result))
        bad['all']['correct'] += 1
        with self.assertRaises(ValueError):
            m.check_metrics(bad,expected)

    def test_signed_differences_and_both_components(self):
        def scores(v):
            return {name:dict(ce=v) for name in m.MODES}
        rows = [dict(model=dict(model=a,seed=s), mixture=scores(j+3.), lm=scores(4.5))
                for a in m.ARMS for j,s in enumerate(m.fe.SEEDS)]
        d = m.compare(dict(scores=scores(4.)),rows)['tied_B']['all']
        self.assertEqual((d['lower'], d['equal'], d['higher'], d['beats_both']),(1,1,1,1))
        self.assertEqual(d['mean_vs_bigram'],0.)
        self.assertEqual(d['mean_vs_lm'],-.5)
        with self.assertRaises(ValueError):
            m.compare(dict(scores=scores(4.)),rows[:-1])


if __name__=='__main__':
    unittest.main()
