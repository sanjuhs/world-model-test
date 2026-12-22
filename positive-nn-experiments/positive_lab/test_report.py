import unittest
from . import report


class Reporting(unittest.TestCase):
    def setUp(self):
        self.rows=[]
        for model,group in [('unigram','baseline'),('previous-token','baseline'),('tied_B','tied64'),
                          ('tied_signed','tied64')]+[(k,'growing64') for k in report.K]:
            for seed in ((None,) if group=='baseline' else report.MAIN):
                values={k:dict(ppl=1 if seed is None else seed,accuracy=.25) for k in ('all','prose','exercises')}
                self.rows.append(dict(model=model,group=group,seed=seed,aggregate=values))

    def test_tied_uses_three_seeds(self):
        control=dict(self.rows[-1],group='mixed64')
        rows=report.language_rows(self.rows+[control])
        self.assertEqual(len(rows),8)
        self.assertEqual(rows[-1],['tied_signed','202.00','202.00','202.00','25.00%'])
        self.assertEqual(len(report.language_rows([r for r in self.rows if r['group']!='tied64'])),6)

    def test_repeated_or_missing_seed(self):
        for bad in (self.rows[:4]+self.rows[5:],self.rows+[self.rows[-1]]):
            with self.assertRaises(AssertionError):
                report.language_rows(bad)
