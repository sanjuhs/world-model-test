import unittest
import torch
from .controls import balanced
from .tying import build, fresh, ARMS
from .tied_lm import TiedLM
from .progression import ProgressiveLM


class Controls(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_schedule(self):
        counts=[list(range(1,150)) for _ in range(4)]
        parts=balanced(counts)
        self.assertEqual(len(set(z for row in parts for z in row)),596)
        for src,row in zip(counts,parts):
            self.assertEqual(sum(src),sum(counts[a][b] for a,b in row))
            self.assertEqual(len(src),len(row))

    def test_matched_models(self):
        for k in ARMS:
            torch.manual_seed(773)
            net=build(k)
            self.assertEqual(sum(p.numel() for p in net.parameters()),41720)
            x=torch.randint(0,50,(4,14))
            _,traces=net(x)
            if k=='tied_B':
                for layer,(h,a,att,hidden,u,z) in zip(net.layers,traces):
                    self.assertFalse(layer.calibrated.item())
                    groups=z.reshape(4,14,30,8).square()
                    target=groups/(.5+groups.sum(-1,keepdim=True))
                    torch.testing.assert_close(h,target.reshape_as(h))
                    self.assertTrue(all(x.min()>=0 for x in (h,a,att,hidden,u,z)))

    def test_tied_progression(self):
        ids=torch.randint(0,4096,(3,13))
        for k in ('tied_B','tied_signed'):
            torch.manual_seed(55)
            net=TiedLM(k,64,2)
            before=net(ids)
            old=list(net.parameters())
            new=net.grow()
            self.assertEqual([id(p) for p in net.parameters()],[id(p) for p in old+new])
            self.assertTrue(torch.equal(net(ids),before))
            net.gain.fill_(1.)
            net(ids).sum().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in new+old))
            self.assertEqual(sum(p.numel() for p in net.parameters()),656385)
            self.assertTrue(all(b.cp for b in net.layers))
            model=TiedLM(k,64,4)
            model.load_state_dict(net.state_dict())
            torch.testing.assert_close(net(ids),model(ids))
            changed=ids.clone()
            changed[:,5:]=0
            torch.testing.assert_close(net(ids)[:,:5],net(changed)[:,:5])
            if k=='tied_B':
                self.assertTrue(all(p.min()>=0 for p in net.parameters()))
                self.assertTrue(all(b.kind=='B' and not b.calibrated for b in net.layers))
                self.assertTrue((net(ids)>=0).all())
                torch.manual_seed(55)
                c=ProgressiveLM('C',64,2)
                for p,q in zip(old,c.parameters()):
                    torch.testing.assert_close(p,q)
