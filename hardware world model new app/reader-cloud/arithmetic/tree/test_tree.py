"""Independent structural, arithmetic, timing and energy consistency checks."""
import csv,unittest
from pathlib import Path
from generate import CORRECTION,compressor

HERE=Path(__file__).resolve().parent


def rows(table,**where):
    with (HERE/(table+'.csv')).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k]==v for k,v in where.items())]


class Tree(unittest.TestCase):
    def test_partial_product(self):
        self.assertEqual(CORRECTION,8736)
        for w in range(16):
            for x in range(256):
                partial=sum(((((w>>i)&(x>>j))&1)^int((i==3)^(j==7)))<<(i+j)
                            for i in range(4) for j in range(8))
                self.assertEqual(4*partial+CORRECTION-(1<<14),
                                 4*((w^8)-8)*((x^128)-128))
        for cut in (2,3,4):
            block='\n'.join(compressor(cut))
            self.assertEqual(block.count('ADDFX1H7R'),104)
            self.assertEqual(block.count('ADDHX1H7R'),12)

    def test_replays(self):
        checks=rows('replays')
        self.assertEqual(len(checks),100)
        self.assertEqual(len(set((r['variant'],r['simulation'],r['pattern']) for r in checks)),100)
        self.assertTrue(all(r['passed']=='1' for r in checks))
        ref={r['pattern']:r['cycles'] for r in rows('replays',variant='final')}
        self.assertEqual(len(ref),10)
        self.assertTrue(all(ref[r['pattern']]==r['cycles'] for r in checks))
        self.assertEqual([int(r['checks']) for r in rows('basis')],[24580]*4)

    def test_windows(self):
        self.assertEqual(len(rows('windows')),8*15)
        self.assertEqual([r['variant'] for r in rows('summary',interface_ok='1')],['final','wide'])
        for variant in rows('summary'):
            sweep=rows('windows',variant=variant['variant'])
            self.assertEqual({int(r['slew_ps']) for r in sweep},{25,50,100,200,300})
            self.assertEqual(len(sweep),15)
            valid=all(min(float(r[k]) for k in ('setup_ns','hold_ns','gate_setup_ns',
                       'gate_hold_ns','x_setup_ns','x_hold_ns'))>=0 and
                      not int(r['pin_violations']) and not int(r['pulse_or_gate_violations'])
                      and float(r['take_max_ns'])<=3.5 for r in sweep)
            self.assertEqual(int(variant['interface_ok']),int(valid))
        for c in ('tt','ss','ff'):
            pins=rows('arrival',corner=c,variant='wide')
            self.assertEqual(sum(int(r['pins']) for r in pins),37)
            self.assertTrue(all(int(r['within_fold_window']) for r in pins))

    def test_powers(self):
        self.assertEqual(len(rows('power')),108)
        for r in rows('power'):
            p=float(r['total_mW'])
            self.assertAlmostEqual(p,sum(float(r[k+'_mW']) for k in ('internal','switching','leakage')),places=4)
            if r['activity']=='quiet':
                continue
            idle,=rows('power',variant=r['variant'],corner=r['corner'],method=r['method'],activity='quiet')
            self.assertAlmostEqual(float(r['increment_pJ_MAC']),(p-float(idle['total_mW']))*1644/8192,places=7)
            self.assertAlmostEqual(float(r['pJ_offered_MAC']),p*1644/8192,places=7)
        for mode in ('random','quantized'):
            criteria=dict(corner='tt',method='vcd_clock',activity=mode)
            ref,=rows('../../stream/clocked/power',variant='tap16',**criteria)
            now,=rows('power',variant='wide',**criteria)
            self.assertLess(float(now['increment_pJ_MAC']),.68*float(ref['increment_pJ_MAC']))

    def test_loaded_inputs(self):
        self.assertEqual(len(rows('chain')),24)
        for r in rows('chain'):
            fail=r['corner']=='ss' and float(r['rx_latest_ns'])>(1.35 if r['variant']=='final' else 1.5)
            self.assertEqual(int(r['passed']),int(not fail))
            if not fail:
                self.assertGreater(min(float(r['setup_ns']),float(r['hold_ns'])),0)
                self.assertLess(float(r['take_latest_ns']),3.5)
        self.assertEqual(len(rows('slew')),45)
        for r in rows('slew',rx_slew_ps='50'):
            name='../../stream/clocked/power' if r['variant']=='tap16' else 'power'
            ref,=rows(name,variant=r['variant'],corner='tt',method='vcd_clock',activity=r['activity'])
            self.assertAlmostEqual(float(ref['total_mW']),float(r['total_mW']),places=6)

    def test_activity(self):
        for r in rows('edges',variant='wide'):
            self.assertEqual(int(r['gated_flops']),1339)
            self.assertEqual(int(r['flops']),1526)
            self.assertEqual(int(r['all_flop_rises']),int(r['gated_rises'])+187*274)
            self.assertEqual(int(r['gated_rises']),0 if r['activity']=='quiet' else 129280)


if __name__=='__main__':
    unittest.main()
