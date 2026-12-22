import time
import unittest
from itertools import islice
import torch
from . import scope as s


class TestScope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows=list(islice(s.d.training(19),67))
        cls.batches=list(s.prior.pack(cls.rows))

    def test_windows(self):
        ids=torch.tensor([s.d.encode('Ada held the pear . Kai gently lifted and put away the cup .')])
        for scope,expected in [('sentence',list(range(5,12))),('six',list(range(6,12))),('all',list(range(12)))]:
            m=s.mask(ids,scope)[0]
            self.assertFalse(m.triu().any())
            self.assertEqual(m[12].nonzero().flatten().tolist(),expected)

    def test_ranges_identical_initialization(self):
        for prefix in ('positive','signed'):
            a=s.create(prefix+'_sentence',89)
            b=s.create(prefix+'_all',89)
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters())))
            self.assertFalse(torch.equal(a.value,a.read))

    def test_batching_and_causality(self):
        x,ns,_=self.batches[0]
        with torch.no_grad():
            for arm in s.MEMORIES:
                model=s.create(arm,315)
                logits,a=model(x,ns)
                torch.testing.assert_close(a.sum(1),torch.ones(len(x)))
                self.assertTrue((a[torch.arange(x.size(1))[None,:]+1>=ns[:,None]]==0).all())
                for j in range(4):
                    gold,_=model(x[j:j+1,:ns[j]],ns[j:j+1])
                    torch.testing.assert_close(logits[j],gold[0],atol=2e-5,rtol=1e-5)
                alt=x.clone()
                alt[torch.arange(len(ns)),ns-1]=(x[torch.arange(len(ns)),ns-1]+1)%20
                blind,_=model(x,ns,'blind')
                blind2,_=model(alt,ns,'blind')
                self.assertTrue(torch.equal(blind,blind2))

    def test_training_and_audit(self):
        for arm in s.ARMS:
            model,history=s.fit(arm,127,self.batches,time.time()+30)
            self.assertEqual(history[-1]['step'],2)
            if arm.startswith('positive_'):
                self.assertTrue(all(p.min()>=0 for p in model.parameters()))
                audit=s.ForwardAudit()
                result=s.assess(model,list(s.prior.pack(self.rows[:60])),3,audit=audit)
                self.assertEqual(result[0]['prompts'],60)
                self.assertIn('matmul',audit.ops)

    def test_paired_scoring(self):
        correct=torch.ones(4,6,dtype=torch.bool)
        after=correct.clone()
        after[0,0]=False
        after[1,2]=False
        stats=s.compare((None,None,correct),(None,None,after))
        self.assertEqual(stats,{'both_changed':15,'affected':16,'both_fixed':7,'unaffected':8,'all_twelve':2,'n_scenes':4})

    def test_validation_group_contract(self):
        s.check_cases(s.d.cases('val'))
