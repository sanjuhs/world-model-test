"""Independent decoding, fill and power checks for the local chunk schedules."""
import csv
from collections import defaultdict
from math import ceil, isclose
import unittest

import owners as o


def read(filename):
    with (o.HERE/filename).open() as f:
        return list(csv.DictReader(f))


class Ownership(unittest.TestCase):
    def test_switch_decoding_and_row_coverage(self):
        tables=defaultdict(list)
        for row in read('descriptors.csv'):
            name=row.pop('projection')
            d={key:int(value) for key,value in row.items()}
            tables[d['model_B'],d['groups'],name].append(d)
        self.assertEqual(len(tables),len(o.CASES)*5)
        for (_,g,_), desc in tables.items():
            self.assertEqual([d['group_id'] for d in desc],list(range(g)))
            R=ceil(desc[0]['rows']/24)
            Q=desc[0]['cols']//512
            T=ceil(R*Q/g)
            # One bit per column, including the last incomplete row stripe.
            coverage=[0]*R
            contributors=[set() for _ in range(R)]
            for d in desc:
                self.assertEqual(d['trios'],T)
                self.assertIn(d['live_trios'],(T,T-1))
                self.assertEqual(d['col1']==-1,d['switch_at']==0)
                self.assertEqual(d['row_blocks'],R)
                self.assertLess(d['switch_at'],d['live_trios'])
                # Broadcast 96 words per column. Only owners write a slot.
                resident={}
                for col in range(Q):
                    if col in (d['col0'],d['col1']):
                        resident[96*len(resident)]=col
                self.assertIn(len(resident),(1,2))
                for t in range(T):
                    addr=96 if d['switch_at'] and t>=d['switch_at'] else 0
                    self.assertLess(addr+95,256)
                    column=resident[addr]
                    if t>=d['live_trios']:
                        continue
                    flat=d['col0']*R+d['row0']+t
                    self.assertEqual(column,flat//R)
                    r=flat%R
                    self.assertFalse(coverage[r] & (1<<column))
                    coverage[r] |= 1<<column
                    contributors[r].add(d['group_id'])
            self.assertEqual(coverage,[(1<<Q)-1]*R)
            for groups in contributors:
                self.assertEqual(len(groups),Q)
                # Exactly one contiguous arc on the ring, no path solver used.
                self.assertEqual(sum((k-1)%g not in groups for k in groups),1)

    def test_fill_and_geometry(self):
        for m,g in o.CASES:
            b,*_=o.basecase(m,g)
            for mode in o.MODES:
                designs=[r for r in read('projections.csv')
                         if int(r['groups'])==g and int(r['model_B'])==m and r['mode']==mode]
                self.assertEqual(len(designs),5)
                total=lambda key: sum(int(r[key])*int(r['repeats']) for r in designs)
                self.assertEqual(total('trios'),b['trios'])
                self.assertEqual(total('fill_cycles')*128,round(b['vector_Mbit']*1e6))
                self.assertEqual(total('reads')*128,round(b['grouped_Gbit']*1e9))
                self.assertEqual(total('padded_weights')+m*10**9,total('reads')*128)
                self.assertLessEqual(total('writes'),g*total('fill_cycles'))
                self.assertEqual(total('min_reduce_B'),{8:167994660,14:300326004}[m])
                if mode!='columns':
                    self.assertEqual(total('min_reduce_B'),total('ring_byte_hops'))
                if mode=='cyclic':
                    # Derive resident sets from original linear tile coordinates.
                    for r in designs:
                        Q,T=int(r['chunks']),int(r['trios'])
                        used=[len({(g*t+k)%Q for t in range(T)}) for k in range(g)]
                        self.assertEqual(96*sum(used),int(r['writes']))
                        self.assertEqual(max(used),int(r['max_slots']))

    def test_independent_power_rebuild(self):
        for r in read('budget.csv'):
            g,m,c=int(r['groups']),int(r['model_B']),r['corner']
            ref=o.anchor(m,g,c)
            table=o.pick(o.HERE.parent/'views.csv',macro='256x128',corner=c)
            pin=o.pick(o.CTRL/'limits/limits.csv',corner=c,clk_slew_ps=100,input_slew_ps=100,q_load_fF=20)
            # Replace the entire SRAM subtotal, then reconstruct clock-pin delta.
            macros=int(r['macros'])
            hz=float(r['passes_s'])
            dyn=hz*1e-12*(int(r['reads'])*float(table['read_pJ'])+
                           int(r['writes'])*float(table['write_pJ']))
            static=macros*float(table['enabled_uW'])*1e-6
            clk=(macros-11*g)*float(pin['clk_fF'])*1e-15*1.2**2/(6e-9)
            W=ref['input_W']-ref['memory_mW']*.001+(dyn+static+clk)/.90
            self.assertAlmostEqual(W,float(r['projected_input_W']),places=8)
            extra=int(r['ring_byte_hops'])*8*hz*2e-13/.90
            self.assertAlmostEqual(W+extra,float(r['plus_0p2pJ_hop_W']),places=8)
            if r['mode']=='broadcast':
                self.assertAlmostEqual(W,ref['input_W'],places=8)
            if r['mode']=='ring':
                self.assertEqual(macros,g)

    def test_saved_results(self):
        for name,expected in o.sweep().items():
            actual=read(name)
            self.assertEqual(len(expected),len(actual))
            for row,r in zip(actual,expected):
                self.assertEqual(row.keys(),r.keys())
                for k,v in r.items():
                    if isinstance(v,str):
                        self.assertEqual(v,row[k])
                    else:
                        self.assertTrue(isclose(v,float(row[k]),rel_tol=1e-9,abs_tol=1e-10),k)


if __name__=='__main__':
    unittest.main()
