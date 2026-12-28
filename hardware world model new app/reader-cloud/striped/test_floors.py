"""Check fixed hardware selection against an independent search of the saved cases."""
import unittest
from floors import trials,choose,HERE,rows,COUNT,SOURCES


class Floor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples=list(trials())
        cls.winners=list(choose(cls.samples))

    def test_archive(self):
        for name,grid,n in [('reply_floor',self.samples,45),('options',self.winners,12)]:
            self.assertEqual(len(grid),n)
            for old,new in zip(rows(HERE/(name+'.csv')),grid,strict=True):
                self.assertEqual(old.keys(),new.keys())
                for k,v in new.items():
                    if v is None:self.assertEqual(old[k],'')
                    elif isinstance(v,str):self.assertEqual(old[k],v)
                    else:self.assertAlmostEqual(float(old[k]),v,delta=1e-8)

    def test_replies(self):
        for r in self.samples:
            self.assertEqual(r['subwatt'],0)
            self.assertGreater(r['min_reply_W'],1.)
            self.assertLessEqual(r['min_reply_W'],r['mean_W'])
            self.assertLessEqual(r['mean_W'],r['max_reply_W'])
            self.assertLessEqual(r['lowest_reply_tps'],r['tps'])
            self.assertLessEqual(r['hits150'],r['hits125'])
            self.assertLessEqual(r['hits125'],r['hits100'])
            for speed in (100,125,150):
                self.assertEqual(r[f'hits{speed}']==COUNT,r['lowest_reply_tps']>=speed)

    def test_choices(self):
        for q in self.winners:
            speed=q['target']
            qualified={}
            for source in SOURCES:
                qualified[source]={(r['groups'],r['period']):r['mean_W'] for r in self.samples
                    if r['source']==source and 138<=r['period']*q['issue_cap']
                    and r['tps']>=speed and r[f'hits{speed}']>=q['required']}
            complete=set.intersection(*(set(k) for k in qualified.values()))
            self.assertEqual(q['options'],len(complete))
            if complete:
                power,g,p=min((max(k[design] for k in qualified.values()),*design) for design in complete)
                self.assertEqual((q['groups'],q['period'],q['max_mean_W']),(g,p,power))
            else:
                self.assertIsNone(q['groups'])
                self.assertEqual((speed,q['required'],q['issue_cap']),(150,4096,.85))

if __name__=='__main__':
    unittest.main()
