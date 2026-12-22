"""Temperature controls. No real model outputs or held-out test data."""
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import calibration as c


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actual_split_and_window_accounting(self):
        manifest = json.loads((c.loader.DATA/'manifest.json').read_text())
        info, batches = c.validation(manifest)
        self.assertEqual([info[k]['records'] for k in ('fit','score')],[2112,2113])
        self.assertEqual(sum(v['tokens'] for v in info.values()),256834)
        for key, part in batches.items():
            self.assertEqual(sum(int((y!=c.loader.IGNORE).sum()) for _,y,_ in part),info[key]['tokens'])
            self.assertEqual(sum(int(mask.sum()) for _,_,mask in part),info[key]['prose'])
            self.assertEqual(sum(int((y==c.loader.EOS).sum()) for _,y,_ in part),info[key]['records'])

    def test_stable_record_and_context_boundaries(self):
        rows = [dict(id=str(i),stage=1,source='numbers',split='val',mode='qa',context=f'Word {i}',tokens=5)
                for i in range(11)]
        rows[0]['group'] = rows[1]['group'] = 'a'
        rows[6]['context'] = rows[7]['context']
        halves = c.split(rows)
        other = c.split(rows[::-1])
        for key, values in halves.items():
            self.assertEqual(c.describe(values), c.describe(other[key]))
            ids = {r['id'] for r in values}
            self.assertEqual('0' in ids,'1' in ids)
            self.assertEqual('6' in ids,'7' in ids)
        rows[5]['split']='train'
        with self.assertRaises(ValueError):
            c.split(rows)

    def test_bigram_reconstruction(self):
        previous = torch.tensor([[2,4,4,7],[2,4,5,0]])
        gold = torch.tensor([[4,4,7,3],[4,5,3,-100]])
        counts = c.fe.Counts([(previous,gold)],vocab=8)
        valid = gold!=-100
        x,y = previous[valid],gold[valid]
        logits = c.bigram_logits(counts,x)
        nll, hit = counts.score(x,y,True)
        obtained = -logits.log_softmax(1).gather(1,y[:,None]).squeeze(1)
        np.testing.assert_allclose(obtained.numpy(),nll,atol=1e-12)
        np.testing.assert_array_equal(logits.argmax(1).eq(y).numpy(),hit)

    def test_scoring_temperature_never_uses_score_labels(self):
        logits = torch.tensor([[3.,0.,-1.],[4.,-2.,0.]])
        lm = torch.tensor([True,False])
        parts = dict(fit=[(logits,torch.tensor([0,0]),lm)],score=[(logits,torch.tensor([1,2]),lm)])
        original = parts['score'][0]
        with patch.object(c,'stream',side_effect=lambda chunks,**kw:iter(chunks)) as stream:
            a = c.measure(parts)
            parts['score'] = parts['fit']
            b = c.measure(parts)
            self.assertEqual(stream.call_count,4)
        self.assertEqual(a['fit'],b['fit'])
        self.assertEqual(a['fit']['selected'],.5)
        self.assertEqual(c.fit([original])['selected'],2.)
        self.assertGreater(a['calibrated']['all']['ce'],a['raw']['all']['ce'])
        self.assertEqual(c.choose({.75:2.,1.25:2.}),.75)
        self.assertEqual(c.choose({.75:2.,1.25:2.,1.:2.}),1.)

    def test_scaled_argmax_ties_and_pooled_loss(self):
        logits = torch.tensor([[1000.,1000.,-1000.],[.12,.13,.14],[.001,.0011,-.1]])
        gold = torch.tensor([0,1,2])
        lm = torch.tensor([True,False,True])
        for temp in c.GRID:
            scored = c.score([(logits,gold,lm)],temp)
            pooled = scored['calibrated']['all']
            self.assertEqual(scored['unchanged_top1'],3)
            self.assertEqual(pooled['correct'],scored['raw']['all']['correct'])
            loss = torch.nn.functional.cross_entropy(logits.double()/temp,gold,reduction='none')
            # Compare in nats. The gold class for the extreme row is tied for first.
            self.assertAlmostEqual(pooled['ce'],loss.mean().item(),places=6)
            self.assertAlmostEqual(pooled['ppl'], math.exp(pooled['ce']))
            self.assertEqual(sum(v['tokens'] for v in pooled['bins']),3)

    def test_expected_calibration_error(self):
        probs = torch.tensor([[.8,.2],[.8,.2],[.55,.45]],dtype=torch.float64)
        s = c.score([(probs.log(),torch.tensor([0,1,0]),torch.tensor([True,True,False]))],1.)
        self.assertEqual(s['raw'],s['calibrated'])
        self.assertAlmostEqual(s['raw']['all']['ece'],(.3*2+.45)/3)
        self.assertEqual(s['raw']['all']['correct'],2)

    def test_random_model_once_per_batch_and_frozen(self):
        net = c.p.ProgressiveLM('C',8,2).eval()
        x = torch.tensor([[2,4,5,0],[2,6,7,8]])
        y = torch.tensor([[4,5,3,-100],[6,-100,8,3]])
        lm = torch.tensor([True]*3 + [False]*3)
        before = {k:v.clone() for k,v in net.state_dict().items()}
        with patch.object(net,'encode',wraps=net.encode) as encode:
            out = c.measure({'fit':[(x,y,lm)], 'score':[(x,y,lm)]},net=net)
            self.assertEqual(encode.call_count,2)
        self.assertEqual(out['fit']['tokens'],6)
        self.assertEqual(out['unchanged_top1'],6)
        for k,v in net.state_dict().items():
            self.assertTrue(torch.equal(before[k],v))

    def test_calibrated_reference_and_gap_sign(self):
        def result(name, seed, before, after):
            return dict(model=dict(model=name,seed=seed),raw={'all':{'ce':before}},
                        calibrated={'all':{'ce':after}})
        records = [result('bigram',0,4.5,4.)]
        records += [result(arm,seed,5.,4.1) for arm in c.ARMS for seed in c.fe.SEEDS]
        gap = c.comparison(records)['C']
        self.assertAlmostEqual(gap['raw'],.5)
        self.assertAlmostEqual(gap['calibrated'],.1)
        self.assertEqual(gap['outcome'],'Narrowed')


if __name__=='__main__':
    unittest.main()
