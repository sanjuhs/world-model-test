"""Use independent teacher-forced evaluations to verify the optimized losses and gradients."""
import unittest
from itertools import chain

import torch
from torch.nn import functional as F

from . import phase15_loss as loss, phase1_train as t


def examples():
    # Two QA examples with shared starts, unequal suffix lengths and a masked LM record.
    prompts=[[10,12,13],[15,16,20,21],[9,8,7,8]]
    candidates=[[(5,6,3),(5,7,6,3)],[(6,8,3),(9,3),(4,3),(6,5,4,3)]]
    qa=[(j,len(prompts[j]),cs[0],tuple(cs[1:])) for j,cs in enumerate(candidates)]
    targets=[prompts[0]+list(candidates[0][0]),prompts[1]+list(candidates[1][0]),prompts[2]+[3]]
    x=torch.zeros((3,8),dtype=torch.long)
    y=torch.full_like(x,-100)
    for i,target in enumerate(targets):
        x[i,:len(target)]=torch.tensor([2]+target[:-1])
        y[i,:len(target)]=torch.tensor(target)
    y[2,:2]=-100
    return x,y,qa


def naive(net,x,y,qa,arm):
    n=(y!=-100).sum()
    logits=net(x)
    scores=F.cross_entropy(logits.transpose(1,2),y,reduction='none')
    total=scores.sum()
    for i,p,suffix,neg in qa:
        if arm=='answer':
            total=total+9*scores[i,p:p+len(suffix)].sum()
            continue
        candidates=[]
        for ans in (suffix,*neg):
            ids=torch.tensor([x[i,:p+1].tolist()+list(ans[:-1])])
            ll=net(ids)[0,p:].log_softmax(-1)
            candidates.append(sum(ll[j,w] for j,w in enumerate(ans)))
        total=total+30*(-torch.stack(candidates).log_softmax(0)[0])
    return total/n


class LossTests(unittest.TestCase):
    def compare(self,arm):
        net=t.model('relu_signed',101)
        x,y,qa=examples()
        expected=naive(net,x,y,qa,arm)
        actual,base,extra=loss.objective(net,x,y,qa,arm)
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(base,F.cross_entropy(net(x).transpose(1,2),y))
        self.assertTrue(extra>0)
        params=list(net.parameters())
        ref=torch.autograd.grad(expected,params)
        grad=torch.autograd.grad(actual,params)
        for a,b in zip(grad,ref,strict=True):
            torch.testing.assert_close(a,b,atol=3e-5,rtol=2e-4)

    def test_contrastive_loss_and_gradients(self):
        self.compare('contrast')

    def test_answer_loss_and_gradients(self):
        self.compare('answer')

    def test_no_qa(self):
        x,y,_=examples()
        net=t.model('relu_signed',101)
        valid=y!=-100
        logits=net.logits(net.encode(x)[0][-1][valid])
        ordinary=F.cross_entropy(logits,y[valid])
        for arm in ('answer','contrast'):
            total,base,extra=loss.objective(net,x,y,[],arm)
            self.assertEqual(0.,extra)
            self.assertTrue(torch.equal(total,ordinary))

    def test_answer_ignores_family(self):
        net=t.model('relu_signed',101)
        x,y,qa=examples()
        no_alternatives=[(i,p,a,None) for i,p,a,_ in qa]
        self.assertTrue(torch.equal(loss.objective(net,x,y,no_alternatives,'answer')[0],
                                    loss.objective(net,x,y,qa,'answer')[0]))

    def test_shared_prefix_and_eos(self):
        net=t.model('relu_signed',101)
        x,y,qa=examples()
        with torch.no_grad():
            a=loss.distractor_nll(net,x,qa)
            for i,p,_,_ in qa:
                x[i,p+1:]=123
            b=loss.distractor_nll(net,x,qa)
            self.assertTrue(torch.equal(a,b))
            self.assertEqual(a.numel(),4)
            self.assertTrue(bool((a>0).all()))
