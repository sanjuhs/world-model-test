import unittest
import torch
from . import progression as p
from .hill_lm import HillLM,HillBlock,ARMS,gate,ForwardAudit


class TestHill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_gate(self):
        z=torch.tensor([0.,.5,1.,2.,8.],requires_grad=True)
        h=gate(z,torch.tensor(.9999))
        torch.testing.assert_close(h[:4],torch.tensor([0.,.5/257,.5,512/257]))
        h.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue((z.grad>=0).all())
        self.assertTrue((h<=z).all())

    def test_initialization_and_mixing(self):
        ids=torch.randint(100,(4,12))
        for arm in ARMS:
            torch.manual_seed(107)
            model=HillLM(arm,64,2)
            torch.manual_seed(107)
            ref=p.ProgressiveLM(arm[-1],64,2)
            self.assertEqual(sum(x.numel() for x in model.parameters()),590337)
            self.assertEqual(set(ref.state_dict()),set(model.state_dict()))
            for k,x in model.state_dict().items():
                self.assertTrue(torch.equal(ref.state_dict()[k],x))
            self.assertIsInstance(model.layers[0],HillBlock)
            self.assertNotIsInstance(ref.layers[0],HillBlock)
            before,tr=model.encode(ids)
            _,original=ref.encode(ids)
            for k in (1,2,4,5):
                self.assertTrue(torch.equal(tr[0][k],original[0][k]))
            current=model(ids)
            model.grow()
            self.assertTrue(torch.equal(current,model(ids)))
            self.assertTrue(all(isinstance(layer,HillBlock) for layer in model.layers))
            self.assertTrue(all(layer.linear==(arm=='linear_C') for layer in model.layers))

    def test_causal_no_negative_and_finite_grad(self):
        for arm in ARMS:
            model=HillLM(arm,32,2)
            ids=torch.randint(100,(4,20))
            valid=torch.ones_like(ids,dtype=torch.bool)
            for _ in range(2):
                model.train()
                model.zero_grad()
                states,tr=model.encode(ids)
                loss=model.logits(states[-1]).mean()
                loss.backward()
                self.assertTrue(all(torch.isfinite(v.grad).all() for v in model.parameters()))
                model.step_threshold(tr,valid)
            model.eval()
            old=[l.threshold.clone() for l in model.layers]
            other=ids.clone()
            other[:,8:]=2
            with torch.no_grad(),ForwardAudit() as audit:
                first=model(ids)
                second=model(other)
            self.assertIn('matmul',audit.ops)
            self.assertTrue(torch.equal(first[:,:8],second[:,:8]))
            self.assertTrue(all(torch.equal(a,b.threshold) for a,b in zip(old,model.layers)))
