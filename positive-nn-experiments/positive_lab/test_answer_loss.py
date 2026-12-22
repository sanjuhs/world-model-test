import unittest
import torch
from . import answer_loss as al
from .progression import ProgressiveLM
from .tied_lm import TiedLM


class MatchedLoss(unittest.TestCase):
    def test_boundary(self):
        x,y,m=al.pack([(0,'a',[2,7,8],[9,3]),(1,'b',[2,5],[4,6,7,3])])
        self.assertEqual(x.tolist(),[[2,7,8,9,0],[2,5,4,6,7]])
        self.assertEqual(y.tolist(),[[7,8,9,3,-100],[5,4,6,7,3]])
        self.assertEqual(y[m].tolist(),[9,3,4,6,7,3])
        self.assertTrue((m<=y.ne(-100)).all())

    def test_updates(self):
        torch.set_num_threads(1)
        batches=[al.pack([(0,'a',[2,7,8],[9,3]),(1,'b',[2,5],[4,6,7,3])])]
        for kind in al.KINDS:
            for mode,n in [('whole',9),('answer',6)]:
                torch.manual_seed(239)
                cls=TiedLM if kind.startswith('tied_') else ProgressiveLM
                model=cls(kind,24,2)
                y0=model.read.detach().clone()
                state=al.continuation(model,batches,mode,1e14)
                self.assertEqual(state['supervised'],n)
                self.assertFalse(torch.equal(model.read,y0))
                self.assertTrue(all(p.isfinite().all() for p in model.parameters()))
                if model.kind!='signed':
                    self.assertTrue(all(p.min()>=0 for p in model.parameters()))
