import unittest

import numpy as np
import torch

from . import agreement_eval as a
from . import agreement_report as report


class Agreement(unittest.TestCase):
    def test_layout(self):
        x=torch.arange(3*4*2*6*8).view(3,4,2,6,8)
        for mode in ('identity','number','control'):
            z=a.patch(x,mode)
            self.assertTrue(torch.equal(z[...,:2,:],x[...,:2,:]))
            self.assertTrue(torch.equal(z[...,3:,:],x[...,3:,:]))
            donors=x if mode=='identity' else x.flip(2) if mode=='number' else x.roll(-1,0)
            self.assertTrue(torch.equal(z[...,2,:],donors[...,2,:]))
            if mode=='number':
                self.assertTrue(torch.equal(a.patch(z,'number'),x))
        with self.assertRaises(ValueError):
            a.patch(x,'bad')

    def test_choices_and_strict_ties(self):
        y=np.zeros((3,2,2,5))
        y[...,2:]=5
        y[...,0,0]=1
        y[...,1,1]=1
        s=report.choice_stats(y)
        self.assertTrue(s['passed'])
        self.assertEqual((s['hits'],s['choice'],s['contrast'],s['quartet']),(6,1,2,1))
        y[:,0,1,:]=y[:,0,0,:]
        y[:,1,0,:]=y[:,1,1,:]
        s=report.choice_stats(y)
        self.assertEqual((s['hits'],s['congruent'],s['conflict'],s['contrast']),(0,1,0,0))
        self.assertFalse(s['passed'])
        y[...,:2]=0
        s=report.choice_stats(y)
        self.assertEqual((s['choice'],s['hits'],s['ties']),(0,0,12))

    def test_contributions(self):
        y=np.random.default_rng(11).normal(size=(5,6,2,2))
        z=np.tile(y,(9,2,1,1,1,1))
        z[0,0]=y[...,::-1,:]
        z[0,1]=np.roll(y,-1,axis=0)
        z[3,0]=.7*y+.3*z[0,0]
        s=report.patch_stats(y,z)
        contrast=report.margins(y)
        delta=float((contrast[...,0]-contrast[...,1]).mean())
        self.assertAlmostEqual(s[0]['subject'],delta)
        self.assertAlmostEqual(s[3]['subject'],.3*delta)
        self.assertAlmostEqual(s[3]['complement'],.7*delta)
        self.assertAlmostEqual(s[-1]['subject'],0)
        z[8,1]+=np.array([0,1])
        with self.assertRaises(AssertionError):
            report.patch_stats(y,z)

    def test_causal_replay(self):
        # Fresh random toy rows only. No trained checkpoint or saved predictions.
        x=torch.tensor([[[[1,10,11,13,14],[1,10,12,13,14]]],
                        [[[1,10,15,13,14],[1,10,16,13,14]]]])
        for arm in ('B','C','tied_B','signed'):
            net=a.model(arm,711,None)
            full,bare,edits,error=a.assay(net,x,(4,5),True)
            self.assertLess(error,2.e-4)
            self.assertEqual(full.shape,(2,1,2,5))
            self.assertEqual(bare.shape,(2,2,5))
            s=report.patch_stats(full,edits)
            self.assertEqual(len(s),9)
            self.assertAlmostEqual(s[-1]['subject'],0)


if __name__=='__main__':
    unittest.main()
