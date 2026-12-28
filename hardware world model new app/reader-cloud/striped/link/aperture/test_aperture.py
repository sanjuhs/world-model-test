"""Archive checks against baseline timing and direct enumeration of capture delays."""
import itertools,unittest
from probe import D,RX,CORNERS,EARLY,LATE,SLEW,rows,tcl
from align import grid,sources

class Window(unittest.TestCase):
    def test_sta(self):
        runs=rows(D/'sta.csv')
        self.assertEqual(len(runs),540)
        self.assertEqual(sum(int(r['passed']) for r in runs),297)
        self.assertIn('set_input_delay -clock core -min [expr {$early+500*($i%4)}]',tcl())
        original=rows(RX/'guard.csv')
        for r,(c,e,l,t) in zip(runs,itertools.product(CORNERS,EARLY,LATE,SLEW),strict=True):
            self.assertEqual((r['corner'],int(r['earliest_ps']),int(r['latest_ps']),int(r['input_slew_ps'])),(c,e,l,t))
            prior,=[v for v in original if v['build']=='both' and v['corner']==c and
                    v['latest_ps']=='500' and int(v['input_slew_ps'])==t]
            self.assertAlmostEqual(float(r['input_hold_ps']),float(prior['input_hold_ps'])+(e-270),delta=.001)
            self.assertAlmostEqual(float(r['input_setup_ps']),float(prior['input_setup_ps'])-(l-500),delta=.001)
            self.assertEqual(int(r['passed']),int(min(float(r[k]) for k in
                ('setup_ps','hold_ps','input_setup_ps','input_hold_ps'))>=0 and not int(r['violations'])))
            if (e,l)==(270,500):
                for k in ('setup_ps','hold_ps','input_setup_ps','input_hold_ps'):
                    self.assertAlmostEqual(float(r[k]),float(prior[k]),delta=.0001)

    def test_window(self):
        probes=list(sources())
        self.assertEqual(len(probes),6)
        for d,r in zip(rows(D/'align.csv'),grid(),strict=True):
            for k,v in r.items():
                if isinstance(v,str):self.assertEqual(v,d[k])
                else:self.assertAlmostEqual(v,float(d[k]))
            arcs=[(t,row) for key,t,row in probes if key==d['traces']]
            # Independently check the exact integer set for every saved interval.
            for c in range(0,801):
                ok=all(t-float(x['setup_ps'])<=c<=t+float(x['hold_ps']) and
                       r['early_ps']<=float(x['first_ps'])+t-c and
                       float(x['last_ps'])+t-c<=r['late_ps'] for t,x in arcs)
                self.assertEqual(ok,r['low_ps']<=c<=r['high_ps'])
            if (r['early_ps'],r['late_ps'])==(260,515):
                self.assertEqual(r['passed'],1)
                self.assertGreater(r['residual_ps'],53)
                self.assertGreater(r['hold_ps'],15)
                self.assertGreater(r['setup_ps'],22)

if __name__=='__main__':unittest.main()
