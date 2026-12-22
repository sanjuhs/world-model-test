import unittest

import torch
from . import phase15_balanced as b


class BalancedTests(unittest.TestCase):
    def test_questions_and_labels(self):
        for swapped in [True,False]:
            q=list(b.examples(('Ada','Ben'),('pears','apples'),swapped))
            self.assertEqual([y for _,y,_ in q],['Ada','Ben','Ben','Ada'])
            self.assertEqual([y for _,_,y in q],['Ben','Ada','Ada','Ben'])
            self.assertEqual(q[0][0].split('\n')[0],q[1][0].split('\n')[0])
            self.assertEqual(q[0][0].split('\n')[1],q[2][0].split('\n')[1])
            self.assertNotEqual(q[0][0],q[2][0])
            self.assertEqual('Ben wanted apples.' in q[0][0],True)

    def test_single_role_cannot_pass(self):
        yes,no=(-1.,True),(-2.,False)
        d=b.scores([yes,no,no,yes]*1200)
        self.assertEqual((d['exact'],d['whole'],d['choice'],d['preferred']),(1200,0,1200,0))
        self.assertEqual(d['both_questions'],0)
        self.assertEqual(b.scores([yes,no]*2400)['whole'],600)

    def test_shared_parameters(self):
        counts=torch.arange(4096)
        deep=b.initialize(8,counts)
        shallow=b.initialize(2,counts)
        self.assertEqual(len(shallow.layers),2)
        self.assertEqual(len(deep.layers),8)
        for k,v in shallow.state_dict().items():
            self.assertTrue(torch.equal(v,deep.state_dict()[k]),k)
