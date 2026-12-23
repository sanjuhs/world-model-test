"""Unit tests for Track 3 paired-family sampler, single-forward decoupled gradients, curriculum controller, and smoke run."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
import tempfile
import unittest

import torch
from torch.nn import functional as F

from curriculum import corpus_v3 as c3
from positive_lab import track2_architectures as t2a
from positive_lab import track3_curriculum as t3


class Track3CurriculumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_recs = c3.load_stage_records('train', (1, 2, 3, 4))
        cls.val_recs = c3.load_stage_records('val', (1, 2, 3, 4))
        cls.pool = t3.CorpusV3FamilyPool(cls.train_recs)

    def test_paired_batch_composition_and_zero_val_overlap(self) -> None:
        val_prompts = {' '.join(r['prompt'].lower().split()) for r, _ in self.val_recs if r['prompt']}
        rng = random.Random(42)
        for step in (1, 2):
            batch = self.pool.sample_paired_batch((0.25, 0.25, 0.25, 0.25), step, rng)
            self.assertEqual(len(batch), 48)
            counts = Counter(r['source'] for r, _ in batch)
            self.assertEqual(counts['stories'], 10)
            self.assertEqual(counts['domain_drone'], 5)
            self.assertEqual(counts['domain_culinary'] + counts['domain_astronomy'], 5)
            self.assertEqual(counts['domain_culinary'], 3 if step == 1 else 2)
            self.assertEqual(counts['binding'], 12)
            self.assertEqual(counts['belief'], 8)
            self.assertEqual(counts['cognitive_core'], 4)
            self.assertEqual(counts['math_skills'], 4)

            for src, fam_sz in (('binding', 4), ('belief', 4), ('cognitive_core', 2)):
                fams = Counter(r['family_id'] for r, _ in batch if r['source'] == src)
                self.assertTrue(all(v == fam_sz for v in fams.values()), f'Incomplete {src} families: {fams}')
            for r, _ in batch:
                if r['prompt']:
                    self.assertNotIn(' '.join(r['prompt'].lower().split()), val_prompts)

    def test_decoupled_v3_step_matches_two_forward_reference(self) -> None:
        rng = random.Random(99)
        batch = self.pool.sample_paired_batch((0.25, 0.25, 0.25, 0.25), 1, rng)
        bx, by_lang, by_qa = t3.split_lang_qa_targets(batch)
        v_lang, v_qa = by_lang != -100, by_qa != -100
        self.assertTrue(v_lang.any())
        self.assertTrue(v_qa.any())

        for arm in ('t2_semi_down', 't2_nonneg_dualrail_cp_pgd'):
            net_single, meta = t2a.build_arm(arm, 101, vocab=c3.VOCAB, length=c3.MAX_SEQ, layers=6)
            net_ref, _ = t2a.build_arm(arm, 101, vocab=c3.VOCAB, length=c3.MAX_SEQ, layers=6)
            net_ref.load_state_dict(net_single.state_dict())
            sm = float(meta.get('smoothing', 0.0))

            opt_single = torch.optim.AdamW(net_single.parameters(), lr=0.002)
            opt_ref = torch.optim.AdamW(net_ref.parameters(), lr=0.002)

            # Single-forward decoupled step under test.
            ll_s, lq_s, lc_s, qc_s = t3.decoupled_v3_step(net_single, opt_single, batch, smoothing=sm, qa_weight=2.0)

            # Reference two-forward decoupled step.
            opt_ref.zero_grad(set_to_none=True)
            lg1 = net_ref.logits(net_ref.encode(bx)[0][-1])
            loss1 = F.cross_entropy(lg1[v_lang], by_lang[v_lang], label_smoothing=sm)
            loss1.backward()
            gn1 = float(torch.nn.utils.clip_grad_norm_(net_ref.parameters(), 1.0, error_if_nonfinite=True))
            g1 = [p.grad.detach().clone() if p.grad is not None else None for p in net_ref.parameters()]
            opt_ref.zero_grad(set_to_none=True)

            lg2 = net_ref.logits(net_ref.encode(bx)[0][-1])
            loss2 = F.cross_entropy(lg2[v_qa], by_qa[v_qa], label_smoothing=sm)
            loss2.backward()
            gn2 = float(torch.nn.utils.clip_grad_norm_(net_ref.parameters(), 1.0, error_if_nonfinite=True))
            for p, gp in zip(net_ref.parameters(), g1):
                if p.grad is None:
                    p.grad = gp
                elif gp is not None:
                    p.grad.mul_(2.0).add_(gp)
                else:
                    p.grad.mul_(2.0)
            torch.nn.utils.clip_grad_norm_(net_ref.parameters(), 1.5, error_if_nonfinite=True)
            opt_ref.step()
            net_ref.constrain()

            self.assertAlmostEqual(ll_s, float(loss1.item()), places=5)
            self.assertAlmostEqual(lq_s, float(loss2.item()), places=5)
            self.assertEqual(lc_s, gn1 > 1.0)
            self.assertEqual(qc_s, gn2 > 1.0)
            for p1, p2 in zip(net_single.parameters(), net_ref.parameters()):
                torch.testing.assert_close(p1, p2, atol=1e-5, rtol=1e-5)
            t2a.assert_effective_nonneg(net_single)

    def test_curriculum_controller_ramp_floor_and_ceiling(self) -> None:
        # Competence-triggered unlocks.
        ctrl = t3.CurriculumController('smooth_curriculum', total_steps=160)
        self.assertEqual(ctrl.stage_probs(1), (1.0, 0.0, 0.0, 0.0))
        ctrl.update_ema(0.50)
        p_unlock = ctrl.stage_probs(20)  # step >= 0.125*160=20, qa_ema=0.50 < 0.85
        self.assertEqual(ctrl.stage, 2)
        self.assertEqual(ctrl.unlock_events[-1]['reason'], 'competence')
        self.assertEqual(p_unlock, (1.0, 0.0, 0.0, 0.0))
        p_mid = ctrl.stage_probs(25)  # half-way through ramp_steps=10
        self.assertAlmostEqual(sum(p_mid), 1.0, places=6)
        self.assertGreater(p_mid[1], 0.25)
        self.assertGreater(p_mid[0], 0.35)
        p_done = ctrl.stage_probs(30)
        self.assertEqual(p_done, (0.35, 0.65, 0.0, 0.0))

        # Ceiling fallback unlocks even with high qa_ema.
        ctrl_ceil = t3.CurriculumController('smooth_curriculum', total_steps=100)
        ctrl_ceil.update_ema(5.0)
        for st in range(1, 101):
            probs = ctrl_ceil.stage_probs(st)
            self.assertAlmostEqual(sum(probs), 1.0, places=6)
            if ctrl_ceil.stage == 4 and st >= ctrl_ceil.unlock_step + ctrl_ceil.ramp_steps:
                self.assertGreaterEqual(probs[0], 0.15 - 1e-9)
                self.assertGreaterEqual(probs[1], 0.15 - 1e-9)
        self.assertEqual([e['reason'] for e in ctrl_ceil.unlock_events], ['ceiling', 'ceiling', 'ceiling'])
        self.assertEqual(ctrl_ceil.stage, 4)

    def test_smoke_run_writes_valid_json_and_probes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = t3.run_experiment('t2_semi_down', 'smooth_curriculum', seed=101, steps=4, out_dir=Path(td))
            out_json = Path(td) / 't2_semi_down__smooth_curriculum_s101.json'
            out_pt = Path(td) / 't2_semi_down__smooth_curriculum_s101.pt'
            self.assertTrue(out_json.exists())
            self.assertTrue(out_pt.exists())
            probes = res['eval']['probes']
            for k in ('binding', 'belief', 'cognitive_core', 'math_skills',
                      'domain_drone_qa', 'domain_control_qa', 'binding_s12', 'binding_s34'):
                self.assertIn(k, probes)
            self.assertIn('seen_tok_ppl', res['eval'])
            self.assertIn('unseen_tok_count', res['eval'])

    def test_resume_tag_and_start_stage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = t3.run_experiment('t2_semi_down', 'smooth_curriculum', seed=101, steps=2, out_dir=Path(td))
            base_pt = Path(td) / 't2_semi_down__smooth_curriculum_s101.pt'
            self.assertTrue(base_pt.exists())
            ext = t3.run_experiment(
                't2_semi_down', 'smooth_curriculum', seed=101, steps=2,
                out_dir=Path(td), resume_from=base_pt, lr=0.0025, start_stage=4, tag='ext',
            )
            self.assertTrue((Path(td) / 't2_semi_down__smooth_curriculum_ext_s101.json').exists())
            self.assertEqual(ext['history'][0]['stage_probs'], [0.15, 0.15, 0.25, 0.45])
            self.assertEqual(ext['meta']['start_stage'], 4)
            self.assertEqual(ext['meta']['tag'], 'ext')


if __name__ == '__main__':
    unittest.main()
