import unittest
import torch
from .network import Tiny
from .progression import ProgressiveLM


class TinyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(27)

    def test_capacity_and_projection(self):
        x=torch.randint(0,50,(4,14))
        for kind in ('A','B','C','signed'):
            model=Tiny(kind,50).eval()
            self.assertEqual(sum(p.numel() for p in model.parameters()),41720)
            with torch.no_grad():
                if kind!='signed':
                    model.layers[0].q.fill_(-.25)
                    model.project()
                    self.assertTrue(all(p.min()>=0 for p in model.parameters()))
                    self.assertTrue((model.layers[0].q.norm(dim=0)>.99).all())
                scores,tr=model(x)
                self.assertTrue(all(torch.isfinite(s).all() for s in scores))
                for h,a,att,state,u,z in tr:
                    torch.testing.assert_close(a.sum(-1),torch.ones_like(a[...,0]))
                    self.assertEqual(int(a.triu(1).count_nonzero()),0)
                    if kind!='signed':
                        self.assertTrue(all(t.min()>=0 for t in (h,a,att,state,u,z)))
                    if kind=='B':
                        self.assertTrue((h.view(4,14,-1,8).sum(-1)<=1.000001).all())
            if kind=='C':
                f=model.layers[0].vo.detach().double()
                self.assertTrue((f@f.T>=0).all())
                self.assertGreaterEqual(torch.linalg.eigvalsh(f@f.T).min().item(),-1e-9)

    def test_growth_and_causality_in_training(self):
        ids=torch.randint(0,4096,(3,12))
        altered=ids.clone()
        altered[:,6:]=torch.randint(0,4096,(3,6))
        altered[1:,:]=torch.randint(0,4096,(2,12))
        for kind in ('A','B','C','signed'):
            m=ProgressiveLM(kind,32,2).train()
            _,traces=m.encode(ids)
            m.step_threshold(traces,torch.ones_like(ids,dtype=torch.bool))
            before=m(ids).detach()
            torch.testing.assert_close(before[0,:6],m(altered)[0,:6],atol=1e-5,rtol=1e-5)
            m.grow()
            self.assertTrue(torch.equal(m(ids),before))
            m.gain.fill_(1.)
            m(ids).sum().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))


if __name__=='__main__':
    unittest.main()
