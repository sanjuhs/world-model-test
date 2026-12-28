import csv
import unittest
from pathlib import Path
import route
from validate import packet

HERE=Path(__file__).resolve().parent


class Routes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.projections=list(route.project())
        cls.passes=list(route.summarize(cls.projections))

    def test_archived(self):
        for filename, computed, size in [('projections.csv',self.projections,800),
                                         ('passes.csv',self.passes,160)]:
            with (HERE/filename).open() as f:
                saved=list(csv.DictReader(f))
            self.assertEqual(len(saved),size)
            for x,y in zip(saved,computed):
                self.assertEqual(x,{k:str(v) for k,v in y.items()})

    def test_service(self):
        self.assertEqual(sum(not r['guard_ok'] for r in self.passes),8)
        for r in self.passes:
            self.assertEqual(r['guard_ok'],int(r['period']!=138 or r['groups']<28))
            self.assertEqual(r['dwell_ok'],1)
            self.assertEqual(r['padding_weights'],r['padded_weights']-r['model_B']*10**9)
            self.assertLessEqual(r['useful_tail_cycles'],r['tail_cycles'])
            self.assertLessEqual(r['tail_cycles'],r['single_sink_tail_cycles'])
            if r['positions']==1:
                self.assertEqual(r['single_sink_tail_cycles'],r['tail_cycles'])

    def test_position_scaling(self):
        for x,y in zip(self.passes[::2],self.passes[1::2]):
            for name in ('trios','cycles_budget','padded_weights','tail_cycles'):
                self.assertEqual(y[name],x[name])
            for name in ('source_scalars','merged_scalars','buffered_scalars',
                         'fill_cycles','fill_writes','reads'):
                self.assertEqual(y[name],3*x[name])

    def test_negative_port(self):
        for case in [(101,28,8,138,1),(117,8,9,196,1),(101,28,16,138,3)]:
            with self.assertRaisesRegex(ValueError,'two commands'):
                packet(*case,1)
            self.assertEqual(packet(*case,2)['buffer_macros'],2)

    def test_known_counts(self):
        for m,g,cycles,banks in [(8,8,16028875,8),(14,14,16083177,56)]:
            r,=[r for r in self.passes if (r['model_B'],r['groups'],r['period'],r['positions'])==
                (m,g,196,1)]
            self.assertEqual((r['total_cycles'],r['activation_macros']),(cycles,banks))
            self.assertEqual(r['buffer_macros'],2)


if __name__=='__main__':
    unittest.main()
