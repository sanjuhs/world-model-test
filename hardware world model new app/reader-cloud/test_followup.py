import math, unittest
from sequence import sequence,sweep
from retime import sweep as sweep_service
from system import rows,forecast,pick
from boundary import case

class Followup(unittest.TestCase):
    def test_bridge(self):
        for corner in ['tt','ss','ff']:
            r=pick('bridge-eco/bridge.csv',variant='retimed',corner=corner,activity='random')
            self.assertGreater(min(float(r[x]) for x in ('setup_ns','hold_ns')),0)
            self.assertEqual(int(r['pin_violations']),0)
        for r in sweep_service():
            self.assertAlmostEqual(r['mac_duty']*r['groups']*4096*.5/137,r['tps']*r['model_B'])
            self.assertLessEqual(r['attention_GMACs']*r['slots_per_attention_MAC'],r['groups']*4096*.5/137+1e-6)
            self.assertEqual(r['active_banks'],6*r['groups'])
            self.assertEqual(r['rate_ok'],int(r['scheduled_tps']>=r['tps']))
            self.assertLess(r['mac_duty'],r['duty'])

    def test_low_load(self):
        r=forecast(8,9,fit=False)
        self.assertAlmostEqual(r['body_Gbps']/r['groups'],19.125)
        self.assertGreater(r['framing_W'],.016*(1.252+1.265))
        self.assertLess(r['framing_W'],forecast(8,10,fit=False)['framing_W'])
        self.assertEqual(forecast(8,10)['groups'],8)
        self.assertFalse(forecast(8,10,fit=False,max_groups=7)['rate_ok'])
        self.assertGreater(forecast(8,10,context=8192)['groups'],8)

    def test_independent_si_units(self):
        # Deliberately use single-bit units, no trial(), workload() or imported constants.
        r=case()
        bits=8_000_000_000*4+8_000_000_000//64*16
        wire=bits/136*138
        stored=bits/136*137
        cache=2*32*1024*(2048+3)*16
        attn=2*32*4096*(2049+2050+2051)
        joules=(stored*.07+wire*.08+24_000_000_000*.20+cache*.50+attn*.50)*1e-12+2*.0002
        fixed=.1+.043+(stored/8/1024)*5e-9
        self.assertAlmostEqual(r['required_W_at_150'],(fixed+joules*150/2.5725)/.9)
        self.assertAlmostEqual(r['pass_ms']/1000,.001+129*2e-6+wire/(43*32*2e9*.85)+cache/(256e9*8))
        self.assertAlmostEqual(r['min_equal_acceptance'],.844809132,places=7)

    def test_perfect_and_rejected(self):
        for p,q,per in [(0,0,1),(1,0,2),(1,1,3)]:
            for n in [1,16,512]:
                r=sequence(p1=p,p2=q,length=n,grow=False,trials=5)
                passes=math.ceil(n/per)
                self.assertEqual(r['passes'],passes)
                self.assertAlmostEqual(r['mean_ms'],passes*case()['pass_ms'])
                self.assertAlmostEqual(r['sampled_aggregate_tps'],r['exact_aggregate_tps'])

    def test_finite_response(self):
        a=sequence(grow=False)
        b=sequence()
        self.assertGreater(a['exact_aggregate_tps'],150)
        self.assertLess(b['exact_aggregate_tps'],150)
        self.assertGreater(b['exact_input_W'],a['exact_input_W'])
        self.assertLess(b['trials_meeting_both'],b['trials']/2)
        self.assertAlmostEqual(b['exact_input_W']*1000,b['exact_mJ_token']*b['exact_aggregate_tps'])

    def test_samples(self):
        for r,stored in zip(sweep(),rows('sequence.csv'),strict=True):
            for key,v in r.items():
                self.assertTrue(math.isclose(v,float(stored[key]),rel_tol=1e-9),key)
            self.assertLess(abs(r['sampled_aggregate_tps']/r['exact_aggregate_tps']-1),.005)
            self.assertLessEqual(r['trials_meeting_both'],r['trials_paced_150_under_W'])
            self.assertLessEqual(r['trials_paced_150_under_W'],r['trials_at_150'])

class FullReply(unittest.TestCase):
    def test_draft_and_pacing(self):
        from challenge import stress
        r=stress()
        # Explicit memory charge and count of issued cycles for each draft step.
        bits=2*100e6*4.25+(2049+2050)*2*8*256*16
        self.assertAlmostEqual(r['draft_start_ms'],.04+1000*bits/(128e9*8))
        self.assertEqual(stress(replicas=1,trials=8)['issue_slots'],3)
        self.assertLess(r['hit_both'],r['trials']*.01)
        self.assertLessEqual(r['hit_both'],r['hit_rate'])
        self.assertGreater(stress(txeff=.6,trials=256)['full_input_W'],r['full_input_W'])
        self.assertLess(stress(burst=True)['tps_p05'],r['tps_p05'])

    def test_challenge_replay(self):
        from challenge import cases
        for a,b in zip(cases(),rows('challenge.csv'),strict=True):
            for key,x in a.items():
                self.assertTrue(math.isclose(x,float(b[key]),rel_tol=1e-9,abs_tol=1e-11),key)
            self.assertLessEqual(a['hit_both'],a['hit_rate'])
            self.assertAlmostEqual(a['mean_mJ_token']*a['aggregate_tps'],1000*a['full_input_W'])

    def test_continuous(self):
        from challenge import stress
        data=rows('continuous.csv')
        self.assertEqual(len(data),594)
        for x in data:
            self.assertLessEqual(int(x['unpaced_both']),int(x['hit_rate']))
            self.assertAlmostEqual(float(x['aggregate_tps'])*float(x['mean_mJ_token']),
                                   1000*float(x['full_input_W']),places=5)
            if float(x['unpaced_min_W'])>=1:
                self.assertEqual(int(x['unpaced_both']),0)
        for g in (43,48,52,64):
            r=stress(g=g,burst=True,limit=100,folds=4,util=.7,continuous=True)
            raw=pick('continuous.csv',groups=g,model_B=8,target_tps=100,attention_slots=4,
                     utilization=.7,rejection_bursts=1,p1=.85)
            self.assertEqual(r['unpaced_both'],int(raw['unpaced_both']))
            self.assertAlmostEqual(r['full_input_W'],float(raw['full_input_W']))
            self.assertLessEqual(r['core_GMACs'],.7*g*3*4096*.5/137+1e-6)
        self.assertEqual(stress(continuous=True)['unpaced_both'],0)

if __name__=='__main__':
    unittest.main()
