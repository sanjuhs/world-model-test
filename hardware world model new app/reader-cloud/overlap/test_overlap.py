import csv
import hashlib
import unittest
import numpy as np
import overlap as ov
import stress


def load(name):
    with (ov.HERE/name).open() as stream:
        return list(csv.DictReader(stream))


class Overlap(unittest.TestCase):
    def test_schedule(self):
        for c in [*ov.settings(),*stress.settings()]:
            occupancy=np.zeros((c.groups,ov.END+c.pre_ns),int)
            for i,new,wake,times in ov.schedule(c):
                self.assertEqual(times.step,4)
                self.assertGreaterEqual(times.step,float(ov.CORNER['min_cycle_ns']))
                if new and times:
                    self.assertGreaterEqual(times[0]-wake,4)
                occupancy[i//8,list(times)]+=1
            self.assertTrue((occupancy[:,ov.START::2]==2).all())
            self.assertTrue((occupancy[:,ov.START+1::2]==0).all())

    def test_decks_and_charge(self):
        for fname,cases in [('results.csv',ov.settings()),('stress.csv',stress.settings())]:
            rows=load(fname)
            self.assertEqual(len(rows),72 if fname=='results.csv' else 22)
            for c,r in zip(cases,rows,strict=True):
                self.assertEqual(hashlib.sha256(ov.source(c).encode()).hexdigest(),r['sha256'])
                self.assertEqual(int(r['reads']),(40+c.pre_ns)*c.groups)
                self.assertAlmostEqual(float(r['nominal_read_pJ']),8.2656*c.read_factor,places=5)
                self.assertLessEqual(float(r['ready_min_V']),float(r['read_min_V']))
                self.assertGreater(float(r['source_pJ']),0)
                self.assertGreater(float(r['load_pJ_per_read']),0)

    def test_screen(self):
        for r in load('results.csv')+load('stress.csv'):
            lo=min(float(r[k+'_min_V']) for k in ('rail','ready'))
            hi=max(float(r[k+'_max_V']) for k in ('rail','ready'))
            margin=1000*min(lo-1.14,1.26-hi)
            self.assertAlmostEqual(margin,float(r['worst_margin_mV']),places=4)
            self.assertEqual(int(r['pass_screen']),int(margin>=0))

    def test_selected_waveforms(self):
        rows=load('results.csv')
        samples=load('trace.csv')
        for name in ('base','light'):
            for width in ('512','640'):
                points=[r for r in samples if r['case']==name and r['parallel']==width]
                time=np.array([float(r['time_ns']) for r in points])
                self.assertTrue((np.diff(time)>0).all())
                self.assertGreater(len(time),180)
                self.assertLess(float(points[0]['waking_V']),.01)
                self.assertGreater(float(points[-1]['waking_V']),1.14)
                ref=next(r for r in rows if r['name']==name and r['parallel']==width)
                self.assertAlmostEqual(min(float(r['reading_V']) for r in points),
                                       float(ref['read_min_V']),places=6)
                self.assertEqual(int(ref['pass_screen']),int(name=='light' or width=='640'))

    def test_refinement(self):
        for file in ('results.csv','stress.csv'):
            rows=load(file)
            for r in rows:
                if r['step_ps']!='4':
                    continue
                fields=set(ov.Case.__annotations__)-{'step_ps','name'}
                ref=next(s for s in rows if s['step_ps']=='8' and s['name']!='no_wake'
                         and all(s[k]==r[k] for k in fields))
                self.assertLess(abs(float(r['worst_margin_mV'])-float(ref['worst_margin_mV'])),.15)
                self.assertEqual(r['pass_screen'],ref['pass_screen'])

    def test_isolated_width(self):
        ref=load('width.csv')
        for r in ref:
            self.assertAlmostEqual(float(r['total_width_um']),int(r['parallel'])*1.44)
            self.assertAlmostEqual(float(r['total_wake_pJ']),
                float(r['gate_charge_pJ'])+float(r['wake_rail_pJ']),places=5)
            self.assertGreater(float(r['sleep_uW']),0)
        self.assertGreater(float(ref[-1]['wake_peak_mA']),float(ref[0]['wake_peak_mA']))


if __name__=="__main__":
    unittest.main()
