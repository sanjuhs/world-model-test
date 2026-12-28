"""Offline checks using manufactured values and the published aggregates."""
import csv
import unittest
import struct
from unittest.mock import patch
import numpy as np
from sample import (HERE,MODEL,REV,Anonymous,BINS,SHARDS,N,analyze,decode,design,
                    validate,LIMIT)
from summarize import load,summarize,thresholds


class TestSample(unittest.TestCase):
    def test_network_guard(self):
        mark=b'\n#status#'
        good=b'abc'+mark+b'206:bytes 5-7/12'
        self.assertEqual(validate(good,5,3),(b'abc',12))
        for bad in (b'abc'+mark+b'200:',b'bc'+mark+b'206:bytes 5-7/12',
                    b'abc'+mark+b'206:bytes 4-6/12',good[:-2]+b'7',b'abc'):
            with self.assertRaises(ValueError):
                validate(bad,5,3)
        client=Anonymous()
        with patch('sample.subprocess.run') as command:
            with self.assertRaises(ValueError):
                client.get(sorted(SHARDS)[0])
            with self.assertRaises(ValueError):
                client.get('anything',0,8)
            client.reserved=LIMIT
            with self.assertRaises(ValueError):
                client.get(sorted(SHARDS)[0],0,8)
            command.assert_not_called()

    def test_bfloat(self):
        row=[0x0000,0x3F80,0xC000,0xBF00,0x4080,0x0001]
        w=decode(np.array(row*N,dtype='<u2').tobytes(),len(row))
        np.testing.assert_array_equal(w[0],[0,1,-2,-.5,4,2**-133])
        with self.assertRaises(ValueError):
            decode(np.array([0x7f80]*N,dtype='<u2').tobytes(),1)

    def test_span(self):
        blocks=np.ones((5,16,64))
        blocks[1,0]*=32
        blocks[2,0]*=64
        blocks[3,:8]*=64
        blocks[4]*=0
        a=analyze((blocks*7).reshape(5,-1))
        self.assertEqual([a[f'span{k}'] for k in (0,5,6)],[2,1,2])
        self.assertEqual((a['admitted'],a['local_only'],a['local_failed']),(3,1,1))
        self.assertEqual(a['quant_err_sq'],0)
        self.assertEqual(a['changed_groups'],23)
        self.assertGreater(a['bounded_err_sq'],0)

    def test_independent_half_and_quantizer(self):
        rng=np.random.default_rng(227)
        w=rng.integers(-3500,3501,size=(16,4096))/65536
        w[:3,:64]*=128
        spans=[]
        err=0
        for row in w.tolist():
            exponents=[]
            for start in range(0,len(row),64):
                values=row[start:start+64]
                binary=struct.pack('<e',max(map(abs,values))/7)
                scale=struct.unpack('<e',binary)[0]
                exponents.append(max(1,int.from_bytes(binary,'little')>>10))
                err+=sum((x-max(-7,min(7,round(x/scale)))*scale)**2 for x in values)
            spans.append(max(exponents)-min(exponents))
        stats=analyze(w)
        self.assertEqual([spans.count(k) for k in BINS],[stats[f'span{k}'] for k in BINS])
        self.assertAlmostEqual(stats['quant_err_sq'],err,places=8)

    def test_nearest_even(self):
        x=np.zeros((1,512))
        x[0,:6]=[-7,7,.5,1.5,-.5,-1.5]
        a=analyze(x)
        self.assertEqual(a['quant_err_sq'],1.)
        self.assertEqual(a['admitted'],0)  # zero groups use effective exponent 1

    def test_plan(self):
        jobs=list(design())
        self.assertEqual(len(jobs),260)
        self.assertEqual(len({(n,s) for n,l,p,r,c,s in jobs}),260)
        self.assertEqual(len({r[0] for r in jobs}),253)
        self.assertEqual({l for n,l,p,r,c,s in jobs},set(range(-1,36)))
        self.assertTrue(all(start%N==0 and 0<=start<=r-N for n,l,p,r,c,start in jobs))
        with (HERE/'provenance.csv').open() as f:
            info,=csv.DictReader(f)
        self.assertEqual((info['model'],info['revision']),(MODEL,REV))
        self.assertEqual(int(info['weight_bytes']),sum(N*c*2 for n,l,p,r,c,start in jobs))
        self.assertLess(int(info['weight_bytes']),int(info['response_bytes']))
        self.assertLessEqual(int(info['response_bytes']),int(info['reserved_bytes']))
        self.assertLessEqual(int(info['reserved_bytes']),LIMIT)
        self.assertEqual(int(info['http_calls'])-int(info['failed_attempts']),273)

    def test_totals(self):
        data=list(load())
        self.assertEqual(len(data),253)
        self.assertEqual(len({(r['layer'],r['projection']) for r in data}),253)
        for r in data:
            self.assertEqual(r['rows'],N if r['projection']!='head' else N*8)
            self.assertEqual(r['rows'],sum(r[f'span{k}'] for k in BINS))
            self.assertEqual(r['admitted'],sum(r[f'span{k}'] for k in range(6)))
            self.assertEqual(r['rows'],r['admitted']+r['rejected'])
            self.assertEqual(r['rejected'],r['local_only']+r['local_failed'])
            self.assertEqual(r['weights'],r['rows']*r['input_dim'])
            self.assertEqual(r['weights'],64*r['groups'])
            self.assertEqual(bool(r['changed_groups']),bool(r['rejected']))
        total=list(summarize(data))[-1]
        self.assertEqual(total['matrix_weights'],7568097280)
        self.assertEqual(total['weights'],21757952)
        self.assertEqual(total['rows'],4160)
        for name,calc in [('summary',summarize),('thresholds',thresholds)]:
            with (HERE/(name+'.csv')).open() as f:
                for actual,expected in zip(csv.DictReader(f),calc(data),strict=True):
                    for k,v in expected.items():
                        if isinstance(v,float):
                            self.assertAlmostEqual(float(actual[k]),v,places=9)
                        else:
                            self.assertEqual(actual[k],str(v))
        vals=list(thresholds(data))
        self.assertEqual((vals[5]['local_bits'],vals[5]['ring_bits']),(36,41))
        self.assertEqual(vals[5]['eligible_rows'],total['admitted'])


if __name__=='__main__':
    unittest.main()
