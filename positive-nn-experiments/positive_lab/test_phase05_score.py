"""Decision rules on synthetic data, independent of active fit directories."""
import math
import unittest

import torch

from . import phase05_score as s, phase05_report as report


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.health = dict(ppl=54., prose_ppl=29., bigram_ppl=70., bigram_prose_ppl=42.,
                           vo_ranks=[1.,1.,2.,3.,6.,6.,6.,6.], delta_ce=.26, delta_ce_l3=.16,
                           state_rank=10.01, gain8=.02, prose_gain8=.0001)
        self.matched = dict(delta=.01, logp_gain=.01)

    def test_thresholds(self):
        self.assertTrue(all(s.gates(self.health, self.matched).values()))
        for name, value, key in (
            ('ppl',55,'language'), ('prose_ppl',30,'language'), ('bigram_ppl',54,'language'),
            ('bigram_prose_ppl',29,'language'), ('vo_ranks',[99,1,1,1,5,9,9,9],'attention'),
            ('delta_ce',.25,'attention'), ('delta_ce_l3',.15,'attention'),
            ('state_rank',10,'context'), ('gain8',.019999,'context'), ('prose_gain8',0,'context'),
        ):
            with self.subTest(name=name):
                gates = s.gates({**self.health,name:value}, self.matched)
                self.assertEqual([k for k,v in gates.items() if not v], [key])
        for field in self.matched:
            self.assertFalse(s.gates(self.health, {**self.matched,field:0})['passage'])

    def test_cells(self):
        cells = list(s.cells())
        self.assertEqual(len(cells), 14)
        self.assertEqual(len({s.path(c) for c in cells}), 14)
        self.assertEqual(sum(s.checkpoint(c).parent == s.base.OUT for c in cells), 8)
        self.assertEqual([sum(c[0]==kind for c in cells) for kind in (*s.A,*s.B)], [3,3,4,4])

    def test_divide(self):
        totals = [0., 0, 0]
        s.add(totals, torch.tensor([1.,3.]), torch.tensor([True,False]))
        s.add(totals, torch.tensor([2.]), torch.tensor([False]))
        expected = dict(tokens=3, ce=2., ppl=math.exp(2.), hits=1, accuracy=1/3)
        self.assertEqual(s.divide(totals), expected)
        for bad in ([0.,0,0],[float('inf'),1,1],[1.,3,2]):
            with self.assertRaises(ValueError):
                s.divide(bad)

    def test_no_validation_smoothing_or_padding(self):
        class Fake:
            def encode(self, x):
                return [x], None
            def logits(self, state):
                return state
        x = torch.tensor([[[0.,6.],[0.,20.],[1.,1.]]])
        y = torch.tensor([[1,s.loader.IGNORE,0]])
        gold, losses, hit = s.predict(Fake(),x,y)
        self.assertEqual(gold.tolist(),[1,0])
        self.assertEqual(hit.tolist(),[True,True])
        self.assertAlmostEqual(losses[0].item(), math.log1p(math.exp(-6)), places=6)
        self.assertAlmostEqual(losses[1].item(), math.log(2.), places=6)

    def test_pair_direction_and_gate_independence(self):
        rows = [dict(kind=k, seed=i, ce=dict.fromkeys(report.LOSSES,float(3+j)), gates=dict(language=True),
                     matched=dict(delta=.01), swaps=dict(both_correct=1), qa=dict(whole_exact_hits=0))
                for i in s.SEEDS for j,k in enumerate(s.A)]
        r = report.pair(rows[::-1])
        self.assertEqual(r['direction']['prose'], s.A[0])
        self.assertEqual(r['mean_ce']['prose'], -1.)
        self.assertAlmostEqual(r['relative_ppl']['v1'], math.exp(-1)-1)
        rows[2]['ce']['prose'] = 4.2
        rows[3]['gates']['language'] = False
        r = report.pair(rows)
        self.assertLess(r['mean_ce']['prose'], 0)
        self.assertIsNone(r['direction']['prose'])
        self.assertEqual(r['eligible'], {s.A[0]:True, s.A[1]:False})
        with self.assertRaises(ValueError):
            report.pair(rows[:-1])
        with self.assertRaises(ValueError):
            report.pair(rows[:-1]+[rows[0]])

    def test_factorial(self):
        rows = [dict(kind=s.B[0], seed=101, ce=dict.fromkeys(report.LOSSES,loss), state_rank=8.,
                     gain8=.03, prose_gain8=.001, bias=b, smoothing=t)
                for loss,(b,t) in zip((5.,4.,3.,1.),
                    [(b,t) for b in ('log1p_init','no_bias') for t in (0.,.03)])]
        rows[-1]['ce']['v2'] = 7.
        rows[-1]['state_rank'] = 7.
        r = report.screen(rows[::-1])
        self.assertEqual(r['effects']['v1'],dict(freeze=-2.5,smooth=-1.5,interaction=-1.))
        self.assertEqual(r['rows'][0]['change']['v1'], -4.)
        self.assertEqual(r['rows'][0]['worse'],['v2','state_rank'])
        with self.assertRaises(ValueError):
            report.screen(rows[1:])
        rows[0]['seed'] = 202
        with self.assertRaises(ValueError):
            report.screen(rows)
