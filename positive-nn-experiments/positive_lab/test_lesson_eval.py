import unittest

import numpy as np

from . import lesson_eval as evaluation
from . import lesson_report as report


def grid(n,s,offset):
    x=np.empty((n,2*s,2,6),dtype=np.int64)
    x[...,0:2]=[2,40]
    x[...,2]=offset+np.arange(n*2).reshape(n,1,2)
    x[...,3:5]=[99,100]
    x[...,5]=offset+2*n+np.arange(s*2).reshape(1,2*s,1)
    return x


class TestTransfer(unittest.TestCase):
    def test_grid(self):
        old,new=grid(4,4,110),grid(3,2,160)
        result=evaluation.cross(old,new)
        self.assertEqual([x.shape for x in result.values()],
                         [(4,8,2,6),(4,4,2,6),(3,8,2,6),(3,4,2,6)])
        np.testing.assert_array_equal(result['new_places'][:,0,:,:3],old[:,0,:,:3])
        np.testing.assert_array_equal(result['new_subjects'][0,:,:,3:],old[0,:,:,3:])
        with self.assertRaises(ValueError):
            evaluation.cross(old,old)
        new[...,3]=new[...,2]
        with self.assertRaises(ValueError):
            evaluation.cross(old,new)

    def test_quartet(self):
        data=np.zeros((24,10,2,5))
        data[...,2:]=3.
        data[...,0,0]=1
        data[...,1,1]=1
        self.assertEqual(report.stats(data)['quartet_hits'],120)
        data[0,0,0,0]=0
        data[0,0,1,1]=0
        self.assertEqual(report.stats(data)['quartet_hits'],119)
        data[1,3,0,0]=0
        self.assertEqual(report.stats(data)['quartet_hits'],118)

    def test_gate_both_conditions_inclusive(self):
        self.assertTrue(report.criteria(60,42))
        self.assertFalse(report.criteria(60,43))
        self.assertFalse(report.criteria(59,0))
        with self.assertRaises(ValueError):
            report.criteria(121,0)

    def test_rank(self):
        data=np.zeros((24,10,2,5))
        data[...,2:]=3.
        data[...,0,3]=1
        data[...,1,4]=1
        self.assertEqual(report.stats(data)['rank_one'],1)
        data[...,0,3]=40
        self.assertEqual(report.stats(data)['rank_one'],.5)
