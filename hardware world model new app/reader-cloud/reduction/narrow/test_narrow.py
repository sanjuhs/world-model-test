"""Exercise row bounds, metadata, oracle and retained simulations without a PDK."""
import csv
import unittest
from eligibility import HERE, exact, metadata, trials, DOT_MAX, DOT_MIN, scale_units
from stimulus import NAMES, generate


def read(name,**criteria):
    with (HERE/(name+'.csv')).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in criteria.items())]


class Narrow(unittest.TestCase):
    def test_limits(self):
        self.assertLess(8*DOT_MAX*2047*32,1<<35)
        self.assertGreater(8*DOT_MAX*2047*32,1<<34)
        self.assertLess(224*DOT_MAX*2047*32,1<<40)
        self.assertGreater(224*DOT_MAX*2047*32,1<<39)
        for b in range(1,26):
            high=((b+5)<<10)+1023
            for x in (DOT_MIN,DOT_MAX):
                scales=[b<<10]+[high]*223
                self.assertEqual(exact([x]*224,scales),(b,x*sum(map(scale_units,scales))))
        self.assertEqual(exact([1]*8,[0,1]*4),(1,4))
        self.assertIsNone(exact([1]*8,[1,7<<10]*4))
        with self.assertRaises(ValueError):
            exact([1]*8,[0x7c00]*8)
        # Each local chunk alone qualifies, but the entire row fails.
        raw=[1<<10]*8+[7<<10]*8
        self.assertIsNone(exact([1]*16,raw))
        self.assertTrue(all(exact([1]*8,raw[i:i+8]) for i in (0,8)))

    def test_preflight(self):
        gold=list(trials())
        self.assertEqual(len(gold),8)
        for actual,expected in zip(read('eligibility'),gold,strict=True):
            self.assertEqual(actual,{k:str(v) for k,v in expected.items()})
            self.assertEqual(expected['eligible'],256 if expected['scale_set']=='ordinary' else 0)

    def test_metadata(self):
        data=read('metadata')
        self.assertEqual(len(data),6)
        for row in data:
            g=metadata(int(row['model_B']),int(row['groups']))
            for k,v in g.items():
                self.assertAlmostEqual(float(row[k]),v,places=5)
            self.assertEqual(g['unique_base_bits'],5*g['output_rows'])
            self.assertEqual(g['repeated_bits']*2176,5*g['padded_bits'])

    def test_replays(self):
        records=read('replays')+read('handoff_replays',build='driven')
        self.assertEqual(len(records),10*26)
        self.assertEqual(len({(r['build'],r['mode']) for r in records}),len(records))
        for r in records:
            self.assertIn(r['mode'],NAMES)
            self.assertEqual(int(r['outputs']),int(r['commits'])*8)
            if r['outputs']!='0':
                self.assertEqual(int(r['first_output'])-int(r['first_commit']),6)
                self.assertEqual(int(r['first_last'])-int(r['first_commit']),13)
            if r['mode'] in ('span6','last_bad','base0','base31','below'):
                self.assertEqual(r['fault'],'0' if r['build'].startswith('full') else '1')
        for mode in ('random','quantized','quiet','varied','span5'):
            self.assertEqual(generate(mode),generate(mode,True))

    def test_timing(self):
        small=read('timing')
        self.assertEqual(len(small),21)
        self.assertEqual({(r['variant'],r['corner']) for r in small if int(r['violations'])},
                         {(name,'ss') for name in ('full20','split8','split16')})
        rows=read('handoff_timing')
        self.assertEqual(len(rows),30)
        for r in rows:
            if r['variant']=='driven':
                self.assertGreater(min(float(r[k]) for k in ('setup_ns','hold_ns')),0)
                self.assertEqual(int(r['violations']),0)
                if r['load_fF']=='100':
                    self.assertEqual(r['in_packer_window'],'1')
            elif r['load_fF']=='100':
                self.assertGreater(int(r['violations']),0)

    def test_power(self):
        for name,n in [('power',168),('handoff_power',240)]:
            rows=read(name)
            self.assertEqual(len(rows),n)
            for r in rows:
                p=float(r['total_mW'])
                self.assertAlmostEqual(p,sum(float(r[k+'_mW']) for k in ('leakage','switching','internal')),places=4)
                if r['activity']=='quiet':
                    idle=p
                else:
                    self.assertAlmostEqual(float(r['incremental_pJ_MAC']),(p-idle)*1644/8192,places=7)
        for r in read('../fold/power',variant='split16',profile='window',method='vcd_clock'):
            control,=read('power',variant='full',method='vcd_clock',corner=r['corner'],activity=r['activity'])
            self.assertAlmostEqual(float(control['total_mW']),float(r['total_mW']),places=5)

    def test_capacitance(self):
        for edge in read('handoff_edges',build='driven'):
            modes=read('handoff_power',variant='driven',corner='tt',method='vcd_clock',activity=edge['activity'])
            by_load={int(m['load_fF']):float(m['switching_mW']) for m in modes}
            self.assertEqual(set(by_load),{5,60,100,150,200})
            flips=int(edge['data_flips'])+int(edge['valid_flips'])
            for load,sw in by_load.items():
                self.assertAlmostEqual(sw-by_load[5],.5*flips*1.2**2*(load-5)/1000/1644,places=6)
            self.assertEqual(int(edge['gated_rises']),0 if edge['activity']=='quiet' else 41152)


if __name__=='__main__':
    unittest.main()
