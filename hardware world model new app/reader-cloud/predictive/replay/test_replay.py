"""Cross-check the archived logic, timing-window and gate-event comparisons offline."""
import csv,unittest
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent


def table(name,**query):
    with (HERE/(name+'.csv')).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k]==v for k,v in query.items())]


class Replay(unittest.TestCase):
    def test_archives(self):
        db=table('netlists')
        self.assertEqual(len(db),11)
        self.assertEqual(len(table('checks')),113)
        self.assertEqual(len(table('edges')),36)
        self.assertEqual(sum(int(n['vcd_mismatches']) for n in db),2)
        for n in db:
            self.assertRegex(n['sha256'],r'^[a-f0-9]{64}$')
            where={'build':n['build'],'top':n['top']}
            verdicts=table('checks',**where)
            self.assertEqual(len(verdicts),int(n['checks']))
            self.assertEqual(len(table('edges',**where)),int(n['waves']))
            self.assertTrue(all(r['verdict'].startswith('PASS') for r in verdicts))
            ref=table('checks',top=n['top'],build='mapped')
            self.assertEqual([(r['case'],r['verdict']) for r in verdicts],
                             [(r['case'],r['verdict']) for r in ref])

    def test_windows(self):
        for row in table('edges'):
            top=row['top']
            bridge=top=='bridge'
            n=int(row['slow_cycles'])
            self.assertEqual(n,274 if top in ('stream','fold') else 552 if row['mode'].endswith('138') else 784)
            self.assertEqual(int(row['last_ps'])-int(row['first_ps']),n*6000)
            self.assertEqual(int(row['duration_ps']),n*6000)
            self.assertEqual(int(row['clk_rises']),n*(3 if bridge else 1))
            self.assertEqual(row['scope'],'pace/dut' if bridge else 'tb/dut')
            self.assertLessEqual(int(row['max_leaf_fanout']),16)
            expected=dict(stream=129280,fold=62656,bridge=626688,packer=34560)[top]
            if row['mode']=='quiet':
                expected=0
            if row['matches_mapped']=='0':
                self.assertEqual((top,row['mode']),('packer','random'))
                expected-=64
            self.assertEqual(int(row['gated_ff_rises']),expected)
            ref,=table('edges',top=top,mode=row['mode'],build='mapped')
            self.assertEqual(int(row['matches_mapped']),int(ref['ff_edges_sha256']==row['ff_edges_sha256']))

    def test_comparable_activity(self):
        for r in table('edges',build='mapped',top='stream'):
            comparison,=table('../../arithmetic/tree/edges',variant='wide',activity=r['mode'])
            self.assertEqual(comparison['gated_rises'],r['gated_ff_rises'])
            self.assertEqual(comparison['all_flop_rises'],r['all_ff_rises'])
        for r in table('edges',build='mapped',top='fold'):
            comparison,=table('../../reduction/fold/edges',build='split16',activity=r['mode'])
            self.assertEqual(comparison['all_flop_rises'],r['all_ff_rises'])
        for r in table('edges',build='mapped',top='bridge'):
            if r['mode']=='quiet':
                continue
            m=r['mode'] if '138' in r['mode'] else r['mode']+'_196'
            comp,=table('../../reduction/handoff/activity',build='loaded16',mode=m)
            self.assertEqual(comp['all_rises'],r['all_ff_rises'])

    def test_clock_race(self):
        for build in ('routed','local'):
            raw,=table('edges',build=build,top='packer',mode='random')
            correction=table('pulses',build=build)
            self.assertEqual(len(correction),4)
            self.assertEqual(int(raw['gated_ff_rises'])+sum(int(q['ff_rises']) for q in correction),34560)
            for q in correction:
                self.assertEqual((q['rises'],q['falls'],q['ff_rises']),('1','1','16'))
            cases=table('variations',build=build)
            self.assertEqual(len(cases),6)
            for r in cases:
                bad=r['mode'] in ('raw','shift')
                self.assertEqual(int(r['mismatched_gate_sequences']),int(bad))
                self.assertEqual((r['output_words'],r['output_flips'],r['memory_root_rises']),('288','9365','40'))
                self.assertEqual(int(r['vcd_gated_ff_rises']),34496 if bad else 34560)


if __name__=='__main__':
    unittest.main()
