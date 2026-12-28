import csv
import unittest
from cases import HERE, MODES, scenario, signed


def table(name):
    with (HERE/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


class Fold(unittest.TestCase):
    def test_exact_width_and_stress(self):
        rows,_,_=scenario('dense')
        extremes=[8*65536*65504*2**24,-8*65024*65504*2**24,0,8]
        self.assertEqual(1+extremes[0].bit_length(),60)
        self.assertGreaterEqual(extremes[1],-(1<<59))
        self.assertEqual([signed(r[13],65) for r in rows[69:73]],extremes)
        self.assertEqual([i for i,r in enumerate(rows) if r[12]],[76,140,204])

    def test_oracle(self):
        saved=table('replays')
        self.assertEqual(len(saved),84)
        for mode in MODES:
            rows,_,stats=scenario(mode)
            # The engine output and the independently recomputed MAC sum agree.
            sums=[0]*8
            i=0
            for t,r in enumerate(rows):
                if r[10] or not r[6]:
                    continue
                sums[i%8]+=signed(r[7],29) << (r[8]-1)
                i+=1
                if r[9]:
                    self.assertEqual(i,64)
                    self.assertEqual(sums,[signed(a[13],65) for a in rows[t+6:t+14]])
                    self.assertEqual([a[11] for a in rows[t+6:t+14]],[1]*8)
                    sums,i=[0]*8,0
            checks=[r for r in saved if r['mode']==mode]
            self.assertGreaterEqual(len(checks),4)
            for record in checks:
                for k,v in stats.items():
                    self.assertEqual(str(v),record[k])
        rows,_,_=scenario('random')
        self.assertEqual([i for i,r in enumerate(rows) if r[12]],[168,305,442,579])

    def test_edges(self):
        for row in table('edges'):
            gated=row['build']!='plain'
            active=row['activity']!='quiet'
            # Five pipelined sets of registers, one accumulator row, then
            # one result word per eight inputs. Eighteen flops are ungated.
            expected=(39+125+106+86+66+60)*128+60*16
            extra=expected if gated and active else 0
            self.assertEqual(int(row['gated_rises']),extra)
            self.assertEqual(int(row['all_flop_rises']),extra+(18 if gated else 980)*274)

    def test_power(self):
        rows=table('power')
        self.assertEqual(len(rows),126)
        values={(r['variant'],r['profile'],r['corner'],r['method'],r['activity']):
                float(r['total_mW']) for r in rows}
        self.assertEqual(len(values),126)
        for r in rows:
            name,profile,c,method,tag=[r[k] for k in ('variant','profile','corner','method','activity')]
            p=values[name,profile,c,method,tag]
            self.assertAlmostEqual(p,sum(float(r[k]) for k in
                ('internal_mW','switching_mW','leakage_mW')),delta=1e-5)
            if tag!='quiet':
                idle=values[name,profile,c,method,'quiet']
                self.assertAlmostEqual((p-idle)*274*6/128,float(r['incremental_pJ_input']))
                self.assertAlmostEqual((p-idle)*274*6/8192,float(r['incremental_pJ_MAC']))
            if profile=='paired':
                self.assertAlmostEqual(p,values[name,'window',c,method,tag],delta=1e-4)
            if name=='plain':
                self.assertAlmostEqual(p,values[name,profile,c,'default',tag],delta=1e-4)

    def test_constraint_windows(self):
        for r in table('arrival'):
            signal=r['output']
            self.assertGreaterEqual(float(r['earliest_ns']),.10)
            self.assertLess(float(r['latest_ns']),2.60 if signal=='commit' else 2.0)
            self.assertLess(float(r['max_slew_ns']),dict(fault=.60,out_exp=.25).get(signal,.45))
        for r in table('timing'):
            self.assertGreater(min(float(r[x]) for x in ('setup_ns','hold_ns')),0)
            self.assertEqual(int(r['violations']),int(r['corner']=='ss' and r['variant']=='plain'))


if __name__=='__main__':
    unittest.main()
