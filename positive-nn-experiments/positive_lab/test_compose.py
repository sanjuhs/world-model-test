import time
import unittest
import torch
from itertools import islice
from . import compose as c


class Compose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data=list(islice(c.d.training(39,True),67))
        cls.stream=list(c.batches(cls.data))

    def test_right_padding(self):
        x,ns,q,qs,_=self.stream[0]
        for sign in ('signed','positive'):
            for mode in ('whole','final'):
                model=c.create(sign,mode,311)
                y=model(x,ns,q,qs)
                for i in range(5):
                    a=model(x[i:i+1,:ns[i]],ns[i:i+1],q[i:i+1,:qs[i]],qs[i:i+1])
                    torch.testing.assert_close(a[0],y[i],atol=2.e-5,rtol=1.e-5)

    def test_masked_query(self):
        x,ns,q,qs,_=self.stream[0]
        for sign in ('positive','signed'):
            model=c.create(sign,'whole',15)
            other=c.create(sign,'final',15)
            self.assertTrue(all(torch.equal(p,k) for p,k in zip(model.parameters(),other.parameters())))
            self.assertTrue(torch.equal(model(x,ns,q,qs,edit='name'),other(x,ns,q,qs)))
            alt=q.clone()
            alt[torch.arange(len(q)),qs-1]=2
            self.assertTrue(torch.equal(model(x,ns,q,qs,edit='no_name'),model(x,ns,alt,qs,edit='no_name')))
            rev=q.clone()
            rev[:,[0,1]]=rev[:,[1,0]]
            torch.testing.assert_close(model(x,ns,q,qs),model(x,ns,rev,qs),atol=2e-5,rtol=1e-5)

    def test_checks(self):
        for mode in ('whole','final'):
            model,hist=c.fit('positive',mode,811,self.stream,time.time()+30)
            self.assertEqual(hist[-1]['step'],2)
            audit=c.s.ForwardAudit()
            with torch.no_grad(),audit:
                model(*self.stream[0][:-1])
            self.assertIn('matmul',audit.ops)
        with self.assertRaises(TimeoutError):
            c.fit('positive','whole',811,self.stream,0)

    def test_dev_blind(self):
        cases=c.d.cases('val')
        rows=cases['novel4']
        held=torch.tensor([c.d.heldout_pair(q[-1],q) for x,q,y in rows])
        self.assertEqual(int(held.sum()),800)
        model=c.create('positive','whole',15)
        batches=list(c.batches(rows,128))
        for mode in ('name','no_name'):
            self.assertEqual(c.assess(model,batches,4,held,edit=mode)[0]['scenes'],0)
