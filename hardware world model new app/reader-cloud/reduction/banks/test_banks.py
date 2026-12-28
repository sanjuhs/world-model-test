"""Independent scalar SRAM replay, per-node capacity and boundary checks."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import unittest

import allocate as a


def read(name):
    with (Path(__file__).resolve().parent/name).open() as f:
        return list(csv.DictReader(f))


class Allocation(unittest.TestCase):
    def test_capture_and_ready_boundaries(self):
        # A short final vector still needs the full 72-cycle capture margin.
        trials=[(0,0,1,0,196,280,280,283), (0,1,1,0,392,396,477,480)]
        self.assertEqual(a.requests(trials,1),[[
            a.Packet(1,'local',392,475,3),a.Packet(1,'incoming',396,475,3)]])
        # Three simultaneous live packets fit. Two operations on adjacent
        # edges may reuse a port. A fourth outstanding packet must spill over.
        jobs=[a.Packet(k,'local',k*72,288+k*72,72) for k in range(4)]
        self.assertEqual(a.place(jobs[:3])[0],1)
        self.assertEqual(a.place(jobs)[0],2)
        # Two simultaneous writes, or a read colliding with a write.
        for onset in (0,288,359):
            self.assertEqual(a.place(jobs[:1]+[a.Packet(9,'incoming',onset,600,72)])[0],2)
        self.assertEqual(a.place(jobs[:1]+[a.Packet(9,'incoming',360,600,72)])[0],1)

    def test_scalar_replay(self):
        summary=read('summary.csv')
        nodes=read('nodes.csv')
        for case in summary:
            g,m=int(case['groups']),int(case['model_B'])
            layout=case['layout']
            physical=[int(row['macros']) for row in nodes
                      if int(row['groups'])==g and row['layout']==layout]
            self.assertEqual(len(physical),g)
            self.assertEqual(sum(physical),int(case['macros']))
            total=0
            for name,reps,rows,cols in a.shapes(m):
                record,=[p for p in read('projections.csv') if int(p['groups'])==g
                         and p['layout']==layout and p['projection']==name]
                plan=a.arrange(layout,rows,cols,g)
                paths=a.assign(rows,cols,g,plan,int(case['direction']))
                data,schedule=a.simulate(paths,g,rows,len(plan[0]),period=196,
                                         offset=196,latency=1,record=True,banked=True)
                expected=Counter()
                for k,row,index,col,local,prev,begin,end in schedule:
                    n=min(72,24*((rows-row*24+7)//8))
                    self.assertEqual(end-begin,n)
                    # Test the 40-cycle preparation and 72-cycle serialization
                    # separately from the allocator's threshold expression.
                    if begin+72>local+196-40:
                        expected[k,row,'local',local,begin,n]+=1
                    if index and prev!=begin:
                        expected[k,row,'incoming',prev,begin,n]+=1
                observed=0
                for k,packets in enumerate(a.requests(schedule,g)):
                    num,placements=a.place(packets)
                    self.assertLessEqual(num,physical[(k+int(record['rotate_by']))%g])
                    ports=defaultdict(list)
                    for b,s,p in placements:
                        self.assertTrue(0<=b<num)
                        self.assertTrue(0<=s<3)
                        key=(k,p.row,p.source,p.write,p.read+2,p.width)
                        self.assertEqual(expected.pop(key),1)
                        ports[b].append((p.write,'write',s,p))
                        ports[b].append((p.read,'read',s,p))
                    for operations in ports.values():
                        # Replay word by word on a single port. Nonempty
                        # cells cannot be overwritten until the read command.
                        mem=[None]*256
                        last=-1
                        for t,op,s,p in sorted(operations,key=lambda x:x[0]):
                            self.assertGreater(t,last)
                            for w in range(p.width):
                                addr=72*s+w
                                # Synthetic 65-bit value and 12-bit tag. The
                                # expected job identity is checked separately.
                                tag=(p.row*72+w)&4095
                                value=((p.row*2+(p.source=='local'))<<8)|w
                                word=(tag<<65)|value
                                if op=='write':
                                    self.assertIsNone(mem[addr])
                                    mem[addr]=word
                                else:
                                    self.assertEqual(mem[addr],word)
                                    mem[addr]=None
                                    observed+=1
                                last=t+w
                        self.assertTrue(all(v is None for v in mem))
                self.assertFalse(expected)
                self.assertEqual(observed,data['buffered_scalars']+data['local_spill_scalars'])
                total+=reps*observed
            self.assertEqual(total,int(case['reads']))
            self.assertEqual(total,int(case['writes']))

    def test_port_collision_detection(self):
        x=a.Packet(1,'local',0,144,72)
        for invalid in (a.Packet(2,'local',71,288,72),a.Packet(3,'incoming',96,210,72)):
            with self.assertRaises(AssertionError):
                a.verify([(0,0,x),(0,1,invalid)],1)
        with self.assertRaises(AssertionError):
            a.verify([(0,0,x),(0,0,a.Packet(2,'incoming',72,216,72))],1)

    def test_regenerated(self):
        files=a.tables()
        for name,n in [('summary.csv',12),('projections.csv',60),('nodes.csv',840)]:
            self.assertEqual(len(files[name]),n)
            self.assertEqual(read(name),[{k:str(v) for k,v in d.items()} for d in files[name]])
        for d in files['summary.csv']:
            self.assertLessEqual(d['macros'],d['unrotated_macros'])
            self.assertLessEqual(d['unrotated_macros'],d['uniform_macros'])
            if d['groups']==56:
                self.assertEqual(d['macros'],0)
                self.assertEqual(d['reads'],0)


if __name__=='__main__':
    unittest.main()
