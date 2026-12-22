import time
import unittest
from itertools import islice
import torch

from . import varied_run as run


class PaddedRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows=list(islice(run.data.training(79,mixed=True),97))
        cls.batches=list(run.pack(cls.rows))
        assert len(cls.batches)==2

    def test_last_token_matches_unpadded(self):
        with torch.no_grad():
            for arm in run.ARMS:
                net=run.build(arm)
                ids,lengths,_=self.batches[0]
                x,tr=run.predict(net,ids,lengths)
                for i,n in enumerate(lengths[:10]):
                    y,_=net(ids[i:i+1,:n])
                    torch.testing.assert_close(x[i],y[-1][0],atol=2.e-5,rtol=1.e-5)
                if arm not in ('signed','tied_signed'):
                    self.assertGreaterEqual(float(x.min()),0)
                    self.assertTrue(all(a.min()>=0 for layer in tr for a in layer))
                if arm=='constant_B':
                    self.assertFalse(net.layers[1].bias.requires_grad)
                    self.assertTrue(net.layers[0].bias.requires_grad)

    def test_threshold_excludes_pads(self):
        with torch.no_grad():
            for arm in ('A','C'):
                net=run.build(arm)
                x,ns,_=self.batches[1]
                _,tr=run.predict(net,x,ns)
                real=torch.arange(x.size(1))[None,:]<ns[:,None]
                self.assertTrue((~real).any())
                self.assertTrue(all(not b.calibrated for b in net.layers))
                for trace in tr:
                    trace[-1][~real]=float('nan')
                run.update_threshold(net,tr,real)
                for b,t in zip(net.layers,tr):
                    self.assertTrue(torch.isfinite(b.threshold).all())
                    torch.testing.assert_close(b.threshold,t[-1][real].mean(0))

    def test_minibatch_and_metrics(self):
        for arm in run.ARMS:
            net,history=run.fit(arm,73,self.batches,time.time()+30)
            self.assertEqual(history[-1]['step'],2)
            rows=self.rows[:60]
            y=run.evaluate(net,list(run.pack(rows,13)),3)
            z=run.evaluate(net,list(run.pack(rows,31)),3)
            for key in ('prompts','scenes','n_scenes','correct','valid_tokens'):
                self.assertEqual(y[key],z[key])
            self.assertEqual(y['valid_tokens'],sum(len(x) for x,_ in rows))
            self.assertEqual(y['n_scenes'],10)
            if net.kind=='B':
                self.assertTrue(all(layer['silent']==0 for layer in y['layers']))
            if net.kind!='signed':
                self.assertTrue(all(p.min()>=0 for p in net.parameters()))

    def test_deadline(self):
        with self.assertRaises(TimeoutError):
            run.fit('signed',37,self.batches,0)
