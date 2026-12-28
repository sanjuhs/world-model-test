"""Check all packed descriptors and rerun each saved serialization case."""
from itertools import groupby
from math import ceil
import csv
import unittest

from sweep import CASES, HERE, plan, shapes, summarize, sweep


class OrderTest(unittest.TestCase):
    def test_every_contribution(self):
        for m,g in CASES:
            for name,layers,rows,cols in shapes(m):
                R,Q=ceil(rows/24),cols//512
                T=ceil(R*Q/g)
                desc=plan(rows,cols,g)
                seen=[set() for _ in range(R)]
                owners=[set() for _ in range(R)]
                dummy=0
                self.assertEqual(len(desc),g)
                for k,seq in enumerate(desc):
                    self.assertEqual(len(seq),T)
                    tags=[c for c,_ in groupby(seq,key=lambda x:x[1])]
                    self.assertIn(len(tags),(1,2))
                    # Broadcast in column order, write into consumption order.
                    slots={tags.index(c):c for c in range(Q) if c in tags}
                    switch=next((j for j,(_,c) in enumerate(seq) if c!=tags[0]),T)
                    for j,(r,c) in enumerate(seq):
                        self.assertEqual(slots[int(j>=switch)],c)
                        if r==R:
                            self.assertEqual(j,T-1)
                            dummy+=1
                        else:
                            self.assertTrue(0<=r<R)
                            self.assertNotIn(c,seen[r])
                            self.assertNotIn(k,owners[r])
                            seen[r].add(c)
                            owners[r].add(k)
                self.assertEqual(dummy,T*g-R*Q)
                for by_col,by_group in zip(seen,owners):
                    self.assertEqual(by_col,set(range(Q)))
                    self.assertEqual(sum((k-1)%g not in by_group for k in by_group),1)

    def test_limits_and_saved_sweep(self):
        table=list(sweep())
        for filename,expected in [('projections.csv',table),('summary.csv',list(summarize(table)))]:
            with (HERE/filename).open() as f:
                records=list(csv.DictReader(f))
            self.assertEqual(len(records),len(expected))
            for row,target in zip(records,expected):
                for k,v in target.items():
                    if isinstance(v,str):
                        self.assertEqual(row[k],v)
                    else:
                        self.assertAlmostEqual(float(row[k]),v)
        self.assertEqual(len(table),180)
        for m,g in CASES:
            for name,_,_,_ in shapes(m):
                results=[x for x in table if x['groups']==g and x['projection']==name]
                self.assertEqual(len(set(d['trios'] for d in results)),1)
                self.assertEqual(len(set(d['dummy_chunks'] for d in results)),1)
                for d in results:
                    if d['variant']=='walk':
                        self.assertLessEqual(d['skew_trios'],25)
                        self.assertLessEqual(d['incoming'],24)
                        self.assertLessEqual(d['local'],3)


if __name__=='__main__':
    unittest.main()
