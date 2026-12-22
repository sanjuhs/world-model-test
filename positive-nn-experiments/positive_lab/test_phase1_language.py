"""Fast invariants for the Phase 1 language comparison; no checkpoints required."""
from copy import deepcopy
import unittest

import torch
from torch.nn import functional as F

from . import phase1_train as t, phase1_score as score, phase1_compare as compare


class Phase1Models(unittest.TestCase):
    def test_common_initialization(self):
        for seed in t.SEEDS:
            a,b,c=[t.model(k,seed) for k in t.KINDS]
            for n in (a,b,c):
                t.validate(n,n.kind)
            self.assertEqual(t.fingerprint(b),t.fingerprint(c))
            self.assertEqual(t.fingerprint(a,True),t.fingerprint(b,True))
            for semi,signed in zip(a.layers,b.layers):
                self.assertTrue(torch.equal(semi.down,signed.down.clamp_min(0)))
                self.assertTrue(bool(signed.down.min()<0))

    def test_activation_and_projection(self):
        x=torch.tensor([[2,6,5,3]])
        for kind in t.KINDS:
            net=t.model(kind,101)
            _,traces=net.encode(x)
            for h,_,_,_,_,z in traces:
                self.assertTrue(torch.equal(h,F.gelu(z) if kind=='true_transformer' else F.relu(z)))
            with torch.no_grad():
                net.layers[0].down[0,0]=-1.
            net.constrain()
            self.assertEqual(float(net.layers[0].down[0,0].detach()),0. if kind=='semi_nonnegative' else -1.)

    def test_causal_scores(self):
        for k in t.KINDS:
            n=t.model(k,202)
            y=n(torch.tensor([[2,4,6,55],[2,4,6,9]]))
            torch.testing.assert_close(y[0,:3],y[1,:3],rtol=1e-5,atol=1e-6)

    def test_no_scale_grid(self):
        self.assertEqual(t.base.SHAPE,dict(vocab=4096,dim=64,layers=8,heads=4,length=128))
        self.assertEqual(len(set(t.path(k,s) for k in t.KINDS for s in t.SEEDS)),9)
        for k,s in [('semi_qk',101),('relu_signed',1)]:
            with self.assertRaises(ValueError):
                t.path(k,s)


class Phase1Scores(unittest.TestCase):
    def test_family_pairs_are_unordered(self):
        rows=[dict(exact=[True,True],choice=[0,1],flips=1),
              dict(exact=[True,False,True,True],choice=[0,3,2,0],flips=5)]
        result=score.pairs(rows)
        self.assertEqual(result['pairs'],7)
        self.assertEqual(result['exact_pairs'],4)
        self.assertEqual(result['choice_pairs'],2)

    def test_intervals_are_paired_and_token_weighted(self):
        a=[[['first','stories',1,1.],['second','stories',3,12.]]]*3
        b=[[['first','stories',1,2.],['second','stories',3,6.]]]*3
        ci=compare.document_interval(a,b,500)
        self.assertEqual(ci['estimate'],1.25)
        self.assertEqual(ci,compare.document_interval(a,b,500))
        self.assertEqual(ci['ci'],[-1.,2.])
        with self.assertRaises(ValueError):
            compare.document_interval(a,[b[0][::-1],*b[1:]],50)

    def test_control_trigger(self):
        interval={'ci':[-.05,-.01]}
        self.assertTrue(compare.triggers([-.01,-.02,-.03],interval))
        for ds in ([0.,-.02,-.03],[-.01,-.02],[-.01,.001,-.03]):
            self.assertFalse(compare.triggers(ds,interval))
        self.assertFalse(compare.triggers([-.02]*3,{'ci':[-.05,0.]}))

    def test_require_both_endpoints_each_seed(self):
        pre={s:dict(families=0,v1_pairs=2) for s in t.SEEDS}
        post={s:dict(families=1,v1_pairs=4) for s in t.SEEDS}
        self.assertTrue(compare.comprehension(post,pre)['passed'])
        for key in ('families','v1_pairs'):
            alt=deepcopy(post)
            alt[101][key]=pre[101][key]
            self.assertFalse(compare.comprehension(alt,pre)['passed'])
        with self.assertRaises(ValueError):
            compare.comprehension({101:post[101]},pre)

    def test_training_cohort_consistency(self):
        records={(k,s):dict(sha256=f'{k}_{s}',initial='clipped' if k==t.KINDS[0] else 'gaussian',
                            common=f'{s}',history=[dict(step=t.STEPS,targets=t.TARGETS,lr=.0003)])
                 for s in t.SEEDS for k in t.KINDS}
        compare.matched(records)
        for key in ('common','initial','sha256','history'):
            other=deepcopy(records)
            cell=other[t.KINDS[1],101]
            if key=='history':
                cell['history'][0]['targets']-=1
            elif key=='sha256':
                cell[key]=records[t.KINDS[2],101][key]
            else:
                cell[key]='unmatched'
            with self.assertRaises(ValueError):
                compare.matched(other)


if __name__=='__main__':
    unittest.main()
