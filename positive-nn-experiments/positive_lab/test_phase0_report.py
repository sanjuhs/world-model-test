import unittest

from . import phase0_report as report


def record(kind, scenes=361):
    h = dict(targets=256834, ppl=54., prose_ppl=29., bigram_ppl=70., bigram_prose_ppl=42.,
             min_deep_vo_rank=6., vo_ranks=[1.] + [6.]*7, delta_ce=.17, delta_ce_l3=-.05,
             state_rank=11., gain8=.020, prose_gain8=.00001)
    h['gates'] = report.health.gates(h)
    b = dict(kind=kind, seed=101, split='val', regime='mixed', primary=scenes/450,
             scores={'3': {'brief': dict(n_scenes=450, scenes=scenes)}})
    return dict(kind=kind, seed=101, health=h, retrieval=b, **report.combine(kind, 101, h, b))


class DecisionTests(unittest.TestCase):
    def test_strict_and_paired(self):
        rows = [record(k, 360 if k in report.STRICT else 450) for k in report.KINDS]
        self.assertEqual(report.decision(rows), 'pause')
        self.assertTrue(all(not r['passed'] for r in rows))
        self.assertTrue(all(r['gates']['binding'] == (r['kind'] not in report.STRICT) for r in rows))
        self.assertEqual(report.decision(rows[:-1]), 'pending')
        self.assertEqual(report.decision(rows[:-1] + [rows[0]]), 'pending')
        rows[0] = record(report.STRICT[0], 361)
        self.assertEqual(report.decision(rows), 'replicate')
        self.assertEqual(report.failures(rows[0]), [])
        rows[0]['seed'] = 202
        with self.assertRaises(ValueError):
            report.decision(rows)

    def test_cannot_mix_tests_between_arms(self):
        rows = [record(k) for k in report.KINDS]
        rows[0]['gates']['context'] = False
        rows[1]['gates']['perplexity'] = False
        self.assertEqual(report.decision(rows), 'pause')

    def test_invalid_inputs(self):
        r = record('nonneg_cp')
        for key, value in [('split','test'), ('regime','uniform'), ('seed',202),
                           ('kind','true_transformer'), ('primary',1.)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                report.combine(r['kind'], 101, r['health'], dict(r['retrieval'], **{key:value}))
        for key, value in [('vo_ranks',[6.]*7), ('ppl',float('nan')), ('state_rank',1.),
                           ('targets',123), ('min_deep_vo_rank',7.)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                report.combine(r['kind'], 101, dict(r['health'], **{key:value}), r['retrieval'])


if __name__ == '__main__':
    unittest.main()
