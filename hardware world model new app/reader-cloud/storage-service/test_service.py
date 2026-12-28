"""Run offline. Unit, storage and byte-replay invariants."""
import unittest
import math
from schedule import read,request,replay,FRAME,PERIODS


class Storage(unittest.TestCase):
    def test_byte_schedule(self):
        for p in PERIODS:
            for fmt in FRAME:
                report=replay(p,fmt,3)
                self.assertEqual(report['peak_queue_bytes'],47 if fmt=='dense' else 32)
                self.assertEqual(report['min_same_bank_ns'],6)
                self.assertGreaterEqual(report['sets'],4)
                self.assertEqual(report['reads'],2*math.ceil(153*FRAME[fmt]/16))

    def test_independent_slot_oracle(self):
        for p in PERIODS:
            for fmt in FRAME:
                # A greedy producer advances when the next logical beat consumes
                # more bytes than the currently fetched prefix contains.
                consumed=lines=0
                prev={}
                for f in range(99):
                    for beat in range(138):
                        consumed+=(FRAME[fmt]-137*16 if beat==0 else 16)
                        if consumed>16*lines:
                            issue,s,pair,row=request(lines,p,fmt,3)
                            expected=(f//3)*3*p+(f%3)*138+beat
                            self.assertEqual(issue+5,expected)
                            self.assertEqual(((s*2048)+row)*3+pair,lines)
                            self.assertGreaterEqual(issue-prev.get((s,pair),-999),3)
                            prev[s,pair]=issue
                            lines+=1
                self.assertEqual(lines,math.ceil(consumed/16))

    def test_corner_limits(self):
        screens=read('timing.csv')
        self.assertEqual(len(screens),144)
        for s in screens:
            required={'FF':1,'TT':2,'SS':3}[s['corner'][:2]]
            self.assertEqual(int(s['isolated_timing']),int(int(s['pairs'])>=required))
            self.assertGreater(float(s['three_tick_Q_margin_ns']),0)
        hot=[s for s in screens if s['corner']=='SS1P08V125CCMAX']
        self.assertTrue(all(float(s['two_tick_Q_margin_ns'])<0 for s in hot))

    def test_capacity_and_wake(self):
        for r in read('capacity.csv'):
            data=sum(int(r[k+'_B']) for k in ('weight','scale','trailer','mask','aligned_pad','group_end_pad'))
            self.assertEqual(data,8*int(r['reads64']))
            self.assertEqual(data+int(r['unused_B']),int(r['macros'])*16384)
            self.assertEqual(int(r['weight_slots'])*17//32+17*int(r['frames']),int(r['frames'])*2193)
            self.assertEqual(int(r['frames'])*2208,int(r['wire_B']))
            self.assertEqual(int(r['macros']),6*int(r['groups'])*int(r['sets_per_group']))
            self.assertEqual(float(r['disc_pct'])>100,r['model_B']=='14')
        for r in read('startup.csv'):
            self.assertGreater(float(r['fill_slack_ns']),0)
            self.assertGreater(float(r['replacement_slack_ns']),0)
            self.assertGreater(float(r['hidden_tps']),float(r['serial_cold_start_per_pass_tps']))
            self.assertGreater(float(r['serial_cold_start_per_pass_tps']),float(r['stop_every_set_tps']))

    def test_rails(self):
        for r in read('energy.csv'):
            total=sum(float(r[k+'_mW']) for k in ('read','clk_pin','wake','enabled','prewarm','sleep'))
            self.assertAlmostEqual(total,float(r['ROM_rail_mW']),places=6)
            self.assertAlmostEqual(total/float(r['tps']),float(r['ROM_rail_mJ_token']),places=7)
            delta=total/.9-float(r['old_retention_input_mW'])-float(r['old_dynamic_input_mW'])
            self.assertAlmostEqual(float(r['cadence_input_W'])+delta/1e3,float(r['replaced_input_W']),places=7)


if __name__=='__main__':
    unittest.main()
