"""Check all archived schedules, throughput and energy, including failure cases."""
import unittest
from network import HERE,CASES,assign,layout,summarize
from system_cost import scenario,sweep,anchor,ETA,fold,hop,packer
from system import rows,pick
from math import ceil
import numpy as np

def typed(record):
    def convert(x):
        try: return int(x)
        except ValueError:
            try: return float(x)
            except ValueError:return x
    return {k:convert(x) for k,x in record.items()}

class Network(unittest.TestCase):
    def table(self,file,expected):
        actual=rows(HERE/file)
        self.assertEqual(len(actual),len(expected))
        for raw,pred in zip(actual,expected,strict=True):
            self.assertEqual(set(raw),set(pred))
            for k,v in pred.items():
                if isinstance(v,float):
                    self.assertAlmostEqual(v,float(raw[k]),delta=max(abs(v)*1e-9,1e-10),msg=k)
                else:
                    self.assertEqual(str(v),raw[k],k)

    def test_routes(self):
        data=list(map(typed,rows(HERE/'routes.csv')))
        self.assertEqual(len(data),720)
        for r in data:
            n,q=r['rows'],r['cols']//512
            sent=8*ceil(n/8) if r['banked'] else n
            self.assertEqual(r['source_scalars'],3*sent)
            self.assertEqual(r['merged_scalars'],3*(q-1)*sent)
            self.assertEqual(r['trios'],ceil(ceil(n/24)*q/r['groups']))
            self.assertEqual(r['bursts'],ceil(n/24)*q)
            self.assertEqual(r['cycles_budget'],r['period']*r['trios'])
            self.assertEqual(r['tail_cycles'],max(0,r['cycles_end']-r['cycles_budget']))
            self.assertLessEqual(r['busiest_fraction'],1)
        self.table('passes.csv',list(summarize(data)))
        self.assertEqual(len(rows(HERE/'checked.csv')),60)
        for r in rows(HERE/'checked.csv'):
            a=pick(HERE/'routes.csv',**{k:r[k] for k in ['model_B','groups','projection','layout','direction']},
                   release_offset=196,latency=1,period=196,banked=1)
            for i,j in [('bursts','active_blocks'),('buffered_scalars','delayed_words'),
                        ('local_spill_scalars','spilled_words'),('cycles_end','cycles')]:
                self.assertEqual(a[i],r[j])
            self.assertEqual(r['tag_collisions'],'0')

    def test_reject_bad_plan(self):
        plan=layout('ordered',4096,14336,48)
        plan[0][0]=plan[1][0]
        with self.assertRaises(AssertionError):assign(4096,14336,48,plan,1)

    def test_ceilings(self):
        from ceilings import sweep as caps, floor_sweep
        frames=list(caps())
        self.table('ceilings.csv',frames)
        self.table('arithmetic.csv',list(floor_sweep()))
        for r in frames:
            self.assertEqual(r['joint_free'],r['on_time'])
            if r['scaled_threshold_95']=='late':
                self.assertLess(r['on_time'],ceil(.95*4096))
            else:
                for price in (34,35,50,60,70,80,90):
                    self.assertEqual(r[f'joint_{price}pct']>=ceil(.95*4096),
                                     r['scaled_threshold_95']>price*.01)
            self.assertAlmostEqual(1+r['mean_room_mJ_per_pass']/r['bundle_rail_mJ'],r['mean_threshold'])
        for a in floor_sweep():
            self.assertAlmostEqual(a['dot_and_fold_W']*a['all_in_pJ_per_weight'],
                                   a['scaled_pJ']+a['local_pJ'])
            if a['rate']>=100:
                self.assertGreater(a['dot_only_W'],1.)

    def test_energy(self):
        records=list(sweep())
        self.table('system_cost.csv',records)
        self.assertEqual(len(records),144)
        for r in records:
            total=sum(v for k,v in r.items() if k.endswith('_mW'))
            self.assertAlmostEqual(total,r['input_W']*1000,places=8)
            self.assertAlmostEqual(r['mJ_token']*r['aggregate_tps'],total,places=8)
            self.assertEqual(r['hop_primary_screen'],int(r['load_fF']<400))
            self.assertLessEqual(r['joint_paced_100'],r['on_time_100'])
            self.assertGreaterEqual(r['input_W'],r['paced_100_W']-1e-10)
            self.assertEqual(r['both150'],0)
            self.assertLess(r['background_W'],r['input_W'])
            if r['local']=='goal':
                self.assertEqual(r['fold_mW'],0.)
            else:
                self.assertGreater(r['fold_mW'],300.)
            if r['groups']==56:
                self.assertEqual(r['macros'],0)
                self.assertEqual(r['buffers_mW'],0)

    def test_clock_stops(self):
        from park import sweep as stops
        data=list(stops())
        self.table('park.csv',data)
        for r in data:
            saved=sum(r[k] for k in ('bridge_saved_mW','engines_saved_mW','output_saved_mW'))
            self.assertAlmostEqual(1000*(r['continuous_W']-r['parked_W']),saved)
            self.assertGreater(r['parked_W'],1)
            self.assertLessEqual(r['raw_utilization']+r['eligible_fraction']+r['fill_fraction'],1)
            if r['policy']=='bridge_mac_gaps' and r['groups'] in (48,72):
                self.assertAlmostEqual(r['prior_saved_mW'],237.5 if r['groups']==48 else 377.5,delta=.1)

    def test_pacing(self):
        for m,g in CASES:
            for front,logic in [('goal','goal'),('random','tap16')]:
                out=scenario(m,g,front=front,logic=logic)
                b,prior,_,num,_,_=anchor(m,g,front,logic)
                t,e,n,power=scenario(m,g,front=front,logic=logic,trials=True)
                np.testing.assert_array_equal(n,num)
                np.testing.assert_allclose(t-prior,n*out['extra_ms_pass'])
                self.assertEqual(len(n),4096)
                dt=np.maximum(0,5120-t)
                self.assertAlmostEqual(out['paced_100_W'],(e+dt*power).mean()/ETA/(t+dt).mean())
                self.assertAlmostEqual(out['rail_room_mJ_pass'],(ETA*t-e).mean()/n.mean())
                # Exact difference from replacing the local 55 nm reducer.
                if logic=='tap16':
                    work=3*b['padded_B']*n.sum()*float(fold(front)['incremental_pJ_MAC'])
                    factor=t.sum()*9*g*float(fold('quiet')['total_mW'])*.001
                    self.assertAlmostEqual(out['fold_mW'],1000*(factor+work)/t.sum()/ETA)
                    pack_idle=float(packer('quiet')['total_mW'])*g
                    pack_active=(float(packer('random')['total_mW'])*g-pack_idle)
                    duty=196*6e-6*n.sum()*b['trios']/t.sum()
                    self.assertAlmostEqual(out['packer_mW'],(pack_idle+duty*pack_active)/ETA,places=5)
                ring=pick(HERE/'passes.csv',model_B=m,groups=g,layout='ordered',direction=1,
                          period=196,offset=196,latency=1,banked=1)
                def price(mode):
                    return (float(hop(mode,200)['total_mW'])-float(hop('quiet',200)['total_mW']))*6
                duty=(int(ring['merged_scalars'])+int(ring['source_scalars']))*n.sum()*6e-6/g/t.sum()
                self.assertTrue(0<duty<.38)
                work=n.sum()*1e-9*(int(ring['merged_scalars'])*price('merge')+
                                   int(ring['source_scalars'])*price('inject'))
                self.assertAlmostEqual(out['ring_mW'],(1000*work/t.sum()+
                                       g*float(hop('quiet',200)['total_mW']))/ETA,places=6)

if __name__=='__main__':
    unittest.main()
