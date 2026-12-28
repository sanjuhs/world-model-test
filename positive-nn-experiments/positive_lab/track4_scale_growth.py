"""Track 4C: Width scaling (dim=64->128), progressive depth growth (2L->4L->6L), and LayerSkip exits.

Controlled arms on corpus_v3 with paired-family decoupled optimization + smooth_curriculum:
  1. t4_semi_w128_6L           : Semi (down >= 0), dim=128, full 6L from scratch (~1.44M params)
  2. t4_semi_w128_grow_ls      : Same 1.44M architecture, 2L->4L->6L growth + L2/L4 LayerSkip exits
  3. t4_dualrail_cp_w64_grow_ls: Strict zero-sub DualRail CP (d_rail=64, dim=128, d_ff_rail=160),
                                 2L->4L->6L growth + L2/L4 LayerSkip exits (smoothing=0.03)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from curriculum import corpus_v3 as c3
from . import v3_sampling as sampling
from . import track2_architectures as t2a
from . import track2_train as t2t
from . import track3_curriculum as t3
from .gpu_utils import configure_runtime, model_device, resolve_device, save_checkpoint
from .network import rms
from .progression import RUNS, write_json
from .track1_binding import ODD_HEADS
from .track1c_crack import TiedTrack1LM

OUT = RUNS / 'track4' / 'balanced_scale'
ARMS = (
    't4_semi_w128_6L',
    't4_semi_w128_grow_ls',
    't4_dualrail_cp_w64_grow_ls',
    't6_semi_w192_grow_ls',
    't6_semi_w128_8L_grow_ls',
    't6_dualrail_cp_w64_topk_grow_ls',
    't6_dualrail_cp_w64_divwta_grow_ls',
    't7_signed_w128_8L_grow_ls',
    't7_semi_w128_12L_grow_ls',
    't7_semi_w256_8L_grow_ls',
    't7_semi_w256_12L_grow_ls',
    't7_dualrail_cp_w64_8L_divwta_grow_ls',
    't7_dualrail_cp_w96_8L_divwta_grow_ls',
    't7_dualrail_cp_w96_8L_divwta32_grow_ls',
    't7_dualrail_cp_w128_8L_divwta_grow_ls',
    't7_dualrail_cp_w128_12L_divwta_grow_ls',
    't8_dualrail_exp_w96_8L_divwta32_grow_ls',
    't8_dualrail_exp_w128_8L_divwta_grow_ls',
    't8_dualrail_exp_w128_12L_divwta_grow_ls',
    't8_signed_w256_8L_grow_ls',
    't8_signed_w256_12L_grow_ls',
    't9_cleanrail_unipolar_w128_8L_grow_ls',
    't9_cleanrail_bipolar_w128_8L_grow_ls',
    't9_cleanrail_unipolar_w128_12L_grow_ls',
    't9_cleanrail_unipolar_w192_8L_grow_ls',
    't10_cleanrail_hybrid_w128_8L_grow_ls',
    't10_cleanrail_hybrid_w192_8L_grow_ls',
    't10_cleanrail_hybrid_w128_12L_grow_ls',
    't10_cleanrail_sbipolar_w192_8L_grow_ls',
    't10_cleanrail_sbipolar_w128_12L_grow_ls',
    't10_cleanrail_sbipolar_w192_12L_grow_ls',
)


def build_scale_arm(arm: str, seed: int, vocab: int = c3.VOCAB, length: int = c3.MAX_SEQ):
    if arm not in ARMS:
        raise ValueError(f'Unknown Track 4C arm: {arm}')
    torch.manual_seed(seed)
    meta = dict(arm=arm, seed=seed, vocab=vocab, length=length, layers=6, heads=4,
                strict=False, semi=False, tied_emb=True, grow_ls=False, smoothing=0.0)
    if arm == 't4_semi_w128_6L':
        net = TiedTrack1LM(arm, vocab, dim=128, layers=6, heads=4, length=length,
                           strict=False, semi=True, tied=ODD_HEADS, strict_past=ODD_HEADS,
                           attn_mode='all_alibi', residual_mode='rms', tied_emb=True)
        meta.update(dim=128, semi=True, grow_ls=False, family='semi_w128')
    elif arm == 't4_semi_w128_grow_ls':
        net = TiedTrack1LM(arm, vocab, dim=128, layers=6, heads=4, length=length,
                           strict=False, semi=True, tied=ODD_HEADS, strict_past=ODD_HEADS,
                           attn_mode='all_alibi', residual_mode='rms', tied_emb=True)
        meta.update(dim=128, semi=True, grow_ls=True, family='semi_w128_grow_ls')
    elif arm == 't4_dualrail_cp_w64_grow_ls':
        net = t2a.PGDDualRailLM(arm, vocab, d_rail=64, layers=6, heads=4, d_ff_rail=160,
                                length=length, tied=ODD_HEADS, strict_past=ODD_HEADS)
        meta.update(dim=128, d_rail=64, strict=True, grow_ls=True,
                    smoothing=0.03, family='strict_dualrail_cp_w64_grow_ls')
    elif arm == 't6_semi_w192_grow_ls':
        net = TiedTrack1LM(arm, vocab, dim=192, layers=6, heads=6, length=length,
                           strict=False, semi=True, tied=(1, 3, 5), strict_past=(1, 3, 5),
                           attn_mode='all_alibi', residual_mode='rms', tied_emb=True)
        meta.update(dim=192, layers=6, heads=6, semi=True, grow_ls=True, family='semi_w192_grow_ls')
    elif arm == 't6_semi_w128_8L_grow_ls':
        net = TiedTrack1LM(arm, vocab, dim=128, layers=8, heads=4, length=length,
                           strict=False, semi=True, tied=ODD_HEADS, strict_past=ODD_HEADS,
                           attn_mode='all_alibi', residual_mode='rms', tied_emb=True)
        meta.update(dim=128, layers=8, heads=4, semi=True, grow_ls=True, family='semi_w128_8L_grow_ls')
    elif arm == 't6_dualrail_cp_w64_topk_grow_ls':
        net = t2a.PGDDualRailLM(arm, vocab, d_rail=64, layers=6, heads=4, d_ff_rail=160,
                                length=length, tied=ODD_HEADS, strict_past=ODD_HEADS,
                                mlp_sparsity='topk', mlp_topk=32)
        meta.update(dim=128, d_rail=64, layers=6, heads=4, strict=True, grow_ls=True,
                    smoothing=0.03, mlp_sparsity='topk', mlp_topk=32,
                    family='strict_dualrail_cp_w64_topk_grow_ls')
    elif arm == 't6_dualrail_cp_w64_divwta_grow_ls':
        net = t2a.PGDDualRailLM(arm, vocab, d_rail=64, layers=6, heads=4, d_ff_rail=160,
                                length=length, tied=ODD_HEADS, strict_past=ODD_HEADS,
                                mlp_sparsity='divwta', mlp_group=16)
        meta.update(dim=128, d_rail=64, layers=6, heads=4, strict=True, grow_ls=True,
                    smoothing=0.03, mlp_sparsity='divwta', mlp_group=16,
                    family='strict_dualrail_cp_w64_divwta_grow_ls')
    elif arm == 't7_signed_w128_8L_grow_ls':
        net = TiedTrack1LM(arm, vocab, dim=128, layers=8, heads=4, length=length,
                           strict=False, semi=False, tied=ODD_HEADS, strict_past=ODD_HEADS,
                           attn_mode='all_alibi', residual_mode='rms', tied_emb=True)
        meta.update(dim=128, layers=8, heads=4, strict=False, semi=False, grow_ls=True,
                    family='signed_w128_8L_grow_ls')
    elif arm == 't7_semi_w128_12L_grow_ls':
        net = TiedTrack1LM(arm, vocab, dim=128, layers=12, heads=4, length=length,
                           strict=False, semi=True, tied=ODD_HEADS, strict_past=ODD_HEADS,
                           attn_mode='all_alibi', residual_mode='rms', tied_emb=True)
        meta.update(dim=128, layers=12, heads=4, semi=True, grow_ls=True,
                    family='semi_w128_12L_grow_ls')
    elif arm == 't7_semi_w256_8L_grow_ls':
        net = TiedTrack1LM(arm, vocab, dim=256, layers=8, heads=8, length=length,
                           strict=False, semi=True, tied=(1, 3, 5, 7), strict_past=(1, 3, 5, 7),
                           attn_mode='all_alibi', residual_mode='rms', tied_emb=True)
        meta.update(dim=256, layers=8, heads=8, semi=True, grow_ls=True,
                    family='semi_w256_8L_grow_ls')
    elif arm == 't7_semi_w256_12L_grow_ls':
        net = TiedTrack1LM(arm, vocab, dim=256, layers=12, heads=8, length=length,
                           strict=False, semi=True, tied=(1, 3, 5, 7), strict_past=(1, 3, 5, 7),
                           attn_mode='all_alibi', residual_mode='rms', tied_emb=True)
        meta.update(dim=256, layers=12, heads=8, semi=True, grow_ls=True,
                    family='semi_w256_12L_grow_ls')
    elif arm == 't7_dualrail_cp_w64_8L_divwta_grow_ls':
        net = t2a.PGDDualRailLM(arm, vocab, d_rail=64, layers=8, heads=4, d_ff_rail=160,
                                length=length, tied=ODD_HEADS, strict_past=ODD_HEADS,
                                mlp_sparsity='divwta', mlp_group=16,
                                attn_scale=22.0, sim_eps=0.02, compete_eps=0.02)
        meta.update(dim=128, d_rail=64, layers=8, heads=4, strict=True, grow_ls=True,
                    smoothing=0.03, mlp_sparsity='divwta', mlp_group=16,
                    attn_scale=22.0, sim_eps=0.02, compete_eps=0.02,
                    family='strict_dualrail_cp_w64_8L_divwta_grow_ls')
    elif arm == 't7_dualrail_cp_w96_8L_divwta_grow_ls':
        net = t2a.PGDDualRailLM(arm, vocab, d_rail=96, layers=8, heads=6, d_ff_rail=256,
                                length=length, tied=(1, 3, 5), strict_past=(1, 3, 5),
                                mlp_sparsity='divwta', mlp_group=16,
                                attn_scale=22.0, sim_eps=0.02, compete_eps=0.02)
        meta.update(dim=192, d_rail=96, layers=8, heads=6, strict=True, grow_ls=True,
                    smoothing=0.03, mlp_sparsity='divwta', mlp_group=16,
                    attn_scale=22.0, sim_eps=0.02, compete_eps=0.02,
                    family='strict_dualrail_cp_w96_8L_divwta_grow_ls')
    elif arm == 't7_dualrail_cp_w96_8L_divwta32_grow_ls':
        net = t2a.PGDDualRailLM(arm, vocab, d_rail=96, layers=8, heads=6, d_ff_rail=256,
                                length=length, tied=(1, 3, 5), strict_past=(1, 3, 5),
                                mlp_sparsity='divwta', mlp_group=32,
                                attn_scale=22.0, sim_eps=0.02, compete_eps=0.02)
        meta.update(dim=192, d_rail=96, layers=8, heads=6, strict=True, grow_ls=True,
                    smoothing=0.03, mlp_sparsity='divwta', mlp_group=32,
                    attn_scale=22.0, sim_eps=0.02, compete_eps=0.02,
                    family='strict_dualrail_cp_w96_8L_divwta32_grow_ls')
    elif arm == 't7_dualrail_cp_w128_8L_divwta_grow_ls':
        net = t2a.PGDDualRailLM(arm, vocab, d_rail=128, layers=8, heads=8, d_ff_rail=320,
                                length=length, tied=(1, 3, 5, 7), strict_past=(1, 3, 5, 7),
                                mlp_sparsity='divwta', mlp_group=32,
                                attn_scale=22.0, sim_eps=0.02, compete_eps=0.02)
        meta.update(dim=256, d_rail=128, layers=8, heads=8, strict=True, grow_ls=True,
                    smoothing=0.03, mlp_sparsity='divwta', mlp_group=32,
                    attn_scale=22.0, sim_eps=0.02, compete_eps=0.02,
                    family='strict_dualrail_cp_w128_8L_divwta_grow_ls')
    elif arm == 't7_dualrail_cp_w128_12L_divwta_grow_ls':
        net = t2a.PGDDualRailLM(arm, vocab, d_rail=128, layers=12, heads=8, d_ff_rail=320,
                                length=length, tied=(1, 3, 5, 7), strict_past=(1, 3, 5, 7),
                                mlp_sparsity='divwta', mlp_group=32,
                                attn_scale=22.0, sim_eps=0.02, compete_eps=0.02)
        meta.update(dim=256, d_rail=128, layers=12, heads=8, strict=True, grow_ls=True,
                    smoothing=0.03, mlp_sparsity='divwta', mlp_group=32,
                    attn_scale=22.0, sim_eps=0.02, compete_eps=0.02,
                    family='strict_dualrail_cp_w128_12L_divwta_grow_ls')
    elif arm == 't8_dualrail_exp_w96_8L_divwta32_grow_ls':
        net = t2a.PGDDualRailLM(arm, vocab, d_rail=96, layers=8, heads=6, d_ff_rail=256,
                                length=length, tied=(1, 3, 5), strict_past=(1, 3, 5),
                                mlp_sparsity='divwta', mlp_group=32,
                                attn_scale=14.0, sim_eps=0.02, compete_eps=0.02,
                                attn_mode='exp_ratio')
        meta.update(dim=192, d_rail=96, layers=8, heads=6, strict=True, grow_ls=True,
                    smoothing=0.01, mlp_sparsity='divwta', mlp_group=32,
                    attn_scale=14.0, sim_eps=0.02, compete_eps=0.02, attn_mode='exp_ratio',
                    family='strict_dualrail_exp_w96_8L_divwta32_grow_ls')
    elif arm == 't8_dualrail_exp_w128_8L_divwta_grow_ls':
        net = t2a.PGDDualRailLM(arm, vocab, d_rail=128, layers=8, heads=8, d_ff_rail=320,
                                length=length, tied=(1, 3, 5, 7), strict_past=(1, 3, 5, 7),
                                mlp_sparsity='divwta', mlp_group=32,
                                attn_scale=14.0, sim_eps=0.02, compete_eps=0.02,
                                attn_mode='exp_ratio')
        meta.update(dim=256, d_rail=128, layers=8, heads=8, strict=True, grow_ls=True,
                    smoothing=0.01, mlp_sparsity='divwta', mlp_group=32,
                    attn_scale=14.0, sim_eps=0.02, compete_eps=0.02, attn_mode='exp_ratio',
                    family='strict_dualrail_exp_w128_8L_divwta_grow_ls')
    elif arm == 't8_dualrail_exp_w128_12L_divwta_grow_ls':
        net = t2a.PGDDualRailLM(arm, vocab, d_rail=128, layers=12, heads=8, d_ff_rail=320,
                                length=length, tied=(1, 3, 5, 7), strict_past=(1, 3, 5, 7),
                                mlp_sparsity='divwta', mlp_group=32,
                                attn_scale=14.0, sim_eps=0.02, compete_eps=0.02,
                                attn_mode='exp_ratio')
        meta.update(dim=256, d_rail=128, layers=12, heads=8, strict=True, grow_ls=True,
                    smoothing=0.01, mlp_sparsity='divwta', mlp_group=32,
                    attn_scale=14.0, sim_eps=0.02, compete_eps=0.02, attn_mode='exp_ratio',
                    family='strict_dualrail_exp_w128_12L_divwta_grow_ls')
    elif arm == 't8_signed_w256_8L_grow_ls':
        net = TiedTrack1LM(arm, vocab, dim=256, layers=8, heads=8, length=length,
                           strict=False, semi=False, tied=(1, 3, 5, 7), strict_past=(1, 3, 5, 7),
                           attn_mode='all_alibi', residual_mode='rms', tied_emb=True)
        meta.update(dim=256, layers=8, heads=8, strict=False, semi=False, grow_ls=True,
                    family='signed_w256_8L_grow_ls')
    elif arm == 't8_signed_w256_12L_grow_ls':
        net = TiedTrack1LM(arm, vocab, dim=256, layers=12, heads=8, length=length,
                           strict=False, semi=False, tied=(1, 3, 5, 7), strict_past=(1, 3, 5, 7),
                           attn_mode='all_alibi', residual_mode='rms', tied_emb=True)
        meta.update(dim=256, layers=12, heads=8, strict=False, semi=False, grow_ls=True,
                    family='signed_w256_12L_grow_ls')
    elif arm == 't9_cleanrail_unipolar_w128_8L_grow_ls':
        net = t2a.PGDCleanRailLM(arm, vocab, d_rail=128, layers=8, heads=8, d_ff=512,
                                 length=length, tied=(1, 3, 5, 7), strict_past=(1, 3, 5, 7),
                                 mlp_mode='unipolar', attn_scale=12.0, cmr_gamma=4.0,
                                 mlp_gamma=6.0, read_eps=0.5)
        meta.update(dim=256, d_rail=128, layers=8, heads=8, strict=True, grow_ls=True,
                    smoothing=0.01, mlp_mode='unipolar', attn_scale=12.0,
                    cmr_gamma=4.0, mlp_gamma=6.0, read_eps=0.5,
                    family='strict_cleanrail_unipolar_w128_8L_grow_ls')
    elif arm == 't9_cleanrail_bipolar_w128_8L_grow_ls':
        net = t2a.PGDCleanRailLM(arm, vocab, d_rail=128, layers=8, heads=8, d_ff=512,
                                 length=length, tied=(1, 3, 5, 7), strict_past=(1, 3, 5, 7),
                                 mlp_mode='bipolar', attn_scale=12.0, cmr_gamma=4.0,
                                 mlp_gamma=6.0, read_eps=0.5)
        meta.update(dim=256, d_rail=128, layers=8, heads=8, strict=True, grow_ls=True,
                    smoothing=0.01, mlp_mode='bipolar', attn_scale=12.0,
                    cmr_gamma=4.0, mlp_gamma=6.0, read_eps=0.5,
                    family='strict_cleanrail_bipolar_w128_8L_grow_ls')
    elif arm == 't9_cleanrail_unipolar_w128_12L_grow_ls':
        net = t2a.PGDCleanRailLM(arm, vocab, d_rail=128, layers=12, heads=8, d_ff=512,
                                 length=length, tied=(1, 3, 5, 7), strict_past=(1, 3, 5, 7),
                                 mlp_mode='unipolar', attn_scale=12.0, cmr_gamma=4.0,
                                 mlp_gamma=6.0, read_eps=0.5)
        meta.update(dim=256, d_rail=128, layers=12, heads=8, strict=True, grow_ls=True,
                    smoothing=0.01, mlp_mode='unipolar', attn_scale=12.0,
                    cmr_gamma=4.0, mlp_gamma=6.0, read_eps=0.5,
                    family='strict_cleanrail_unipolar_w128_12L_grow_ls')
    elif arm == 't9_cleanrail_unipolar_w192_8L_grow_ls':
        net = t2a.PGDCleanRailLM(arm, vocab, d_rail=192, layers=8, heads=6, d_ff=768,
                                 length=length, tied=(1, 3, 5), strict_past=(1, 3, 5),
                                 mlp_mode='unipolar', attn_scale=12.0, cmr_gamma=4.0,
                                 mlp_gamma=6.0, read_eps=0.5)
        meta.update(dim=384, d_rail=192, layers=8, heads=6, strict=True, grow_ls=True,
                    smoothing=0.01, mlp_mode='unipolar', attn_scale=12.0,
                    cmr_gamma=4.0, mlp_gamma=6.0, read_eps=0.5,
                    family='strict_cleanrail_unipolar_w192_8L_grow_ls')
    elif arm == 't10_cleanrail_hybrid_w128_8L_grow_ls':
        modes = ('unipolar',) * 4 + ('sparse_bipolar',) * 4
        net = t2a.PGDCleanRailLM(arm, vocab, d_rail=128, layers=8, heads=8, d_ff=512,
                                 length=length, tied=(1, 3, 5, 7), strict_past=(1, 3, 5, 7),
                                 mlp_mode='hybrid', mlp_modes=modes, attn_scale=12.0,
                                 cmr_gamma=4.0, mlp_gamma=6.0, bipolar_mlp_gamma=7.5,
                                 bipolar_b_inh_init=0.45, bipolar_b_inh_min=0.25,
                                 down_density=0.08, read_eps=0.5)
        meta.update(dim=256, d_rail=128, layers=8, heads=8, strict=True, grow_ls=True,
                    smoothing=0.01, mlp_mode='hybrid', mlp_modes=list(modes), attn_scale=12.0,
                    cmr_gamma=4.0, mlp_gamma=6.0, bipolar_mlp_gamma=7.5,
                    bipolar_b_inh_init=0.45, bipolar_b_inh_min=0.25, down_density=0.08,
                    read_eps=0.5, family='strict_cleanrail_hybrid_w128_8L_grow_ls')
    elif arm == 't10_cleanrail_hybrid_w192_8L_grow_ls':
        modes = ('unipolar',) * 4 + ('sparse_bipolar',) * 4
        net = t2a.PGDCleanRailLM(arm, vocab, d_rail=192, layers=8, heads=6, d_ff=768,
                                 length=length, tied=(1, 3, 5), strict_past=(1, 3, 5),
                                 mlp_mode='hybrid', mlp_modes=modes, attn_scale=12.0,
                                 cmr_gamma=4.0, mlp_gamma=6.0, bipolar_mlp_gamma=7.5,
                                 bipolar_b_inh_init=0.45, bipolar_b_inh_min=0.25,
                                 down_density=0.08, read_eps=0.5)
        meta.update(dim=384, d_rail=192, layers=8, heads=6, strict=True, grow_ls=True,
                    smoothing=0.01, mlp_mode='hybrid', mlp_modes=list(modes), attn_scale=12.0,
                    cmr_gamma=4.0, mlp_gamma=6.0, bipolar_mlp_gamma=7.5,
                    bipolar_b_inh_init=0.45, bipolar_b_inh_min=0.25, down_density=0.08,
                    read_eps=0.5, family='strict_cleanrail_hybrid_w192_8L_grow_ls')
    elif arm == 't10_cleanrail_hybrid_w128_12L_grow_ls':
        modes = ('unipolar',) * 6 + ('sparse_bipolar',) * 6
        net = t2a.PGDCleanRailLM(arm, vocab, d_rail=128, layers=12, heads=8, d_ff=512,
                                 length=length, tied=(1, 3, 5, 7), strict_past=(1, 3, 5, 7),
                                 mlp_mode='hybrid', mlp_modes=modes, attn_scale=12.0,
                                 cmr_gamma=4.0, mlp_gamma=6.0, bipolar_mlp_gamma=7.5,
                                 bipolar_b_inh_init=0.45, bipolar_b_inh_min=0.25,
                                 down_density=0.08, read_eps=0.5)
        meta.update(dim=256, d_rail=128, layers=12, heads=8, strict=True, grow_ls=True,
                    smoothing=0.01, mlp_mode='hybrid', mlp_modes=list(modes), attn_scale=12.0,
                    cmr_gamma=4.0, mlp_gamma=6.0, bipolar_mlp_gamma=7.5,
                    bipolar_b_inh_init=0.45, bipolar_b_inh_min=0.25, down_density=0.08,
                    read_eps=0.5, family='strict_cleanrail_hybrid_w128_12L_grow_ls')
    elif arm == 't10_cleanrail_sbipolar_w192_8L_grow_ls':
        net = t2a.PGDCleanRailLM(arm, vocab, d_rail=192, layers=8, heads=6, d_ff=768,
                                 length=length, tied=(1, 3, 5), strict_past=(1, 3, 5),
                                 mlp_mode='sparse_bipolar', attn_scale=12.0,
                                 cmr_gamma=4.0, mlp_gamma=6.0, bipolar_mlp_gamma=7.5,
                                 bipolar_b_inh_init=0.45, bipolar_b_inh_min=0.25,
                                 down_density=0.08, read_eps=0.5)
        meta.update(dim=384, d_rail=192, layers=8, heads=6, strict=True, grow_ls=True,
                    smoothing=0.01, mlp_mode='sparse_bipolar', attn_scale=12.0,
                    cmr_gamma=4.0, mlp_gamma=7.5, bipolar_mlp_gamma=7.5,
                    bipolar_b_inh_init=0.45, bipolar_b_inh_min=0.25, down_density=0.08,
                    read_eps=0.5, family='strict_cleanrail_sbipolar_w192_8L_grow_ls')
    elif arm == 't10_cleanrail_sbipolar_w128_12L_grow_ls':
        net = t2a.PGDCleanRailLM(arm, vocab, d_rail=128, layers=12, heads=8, d_ff=512,
                                 length=length, tied=(1, 3, 5, 7), strict_past=(1, 3, 5, 7),
                                 mlp_mode='sparse_bipolar', attn_scale=12.0,
                                 cmr_gamma=4.0, mlp_gamma=6.0, bipolar_mlp_gamma=7.5,
                                 bipolar_b_inh_init=0.45, bipolar_b_inh_min=0.25,
                                 down_density=0.08, read_eps=0.5)
        meta.update(dim=256, d_rail=128, layers=12, heads=8, strict=True, grow_ls=True,
                    smoothing=0.01, mlp_mode='sparse_bipolar', attn_scale=12.0,
                    cmr_gamma=4.0, mlp_gamma=7.5, bipolar_mlp_gamma=7.5,
                    bipolar_b_inh_init=0.45, bipolar_b_inh_min=0.25, down_density=0.08,
                    read_eps=0.5, family='strict_cleanrail_sbipolar_w128_12L_grow_ls')
    elif arm == 't10_cleanrail_sbipolar_w192_12L_grow_ls':
        net = t2a.PGDCleanRailLM(arm, vocab, d_rail=192, layers=12, heads=6, d_ff=768,
                                 length=length, tied=(1, 3, 5), strict_past=(1, 3, 5),
                                 mlp_mode='sparse_bipolar', attn_scale=12.0,
                                 cmr_gamma=4.0, mlp_gamma=6.0, bipolar_mlp_gamma=7.5,
                                 bipolar_b_inh_init=0.45, bipolar_b_inh_min=0.25,
                                 down_density=0.08, read_eps=0.5)
        meta.update(dim=384, d_rail=192, layers=12, heads=6, strict=True, grow_ls=True,
                    smoothing=0.01, mlp_mode='sparse_bipolar', attn_scale=12.0,
                    cmr_gamma=4.0, mlp_gamma=7.5, bipolar_mlp_gamma=7.5,
                    bipolar_b_inh_init=0.45, bipolar_b_inh_min=0.25, down_density=0.08,
                    read_eps=0.5, family='strict_cleanrail_sbipolar_w192_12L_grow_ls')
    else:
        raise ValueError(arm)
    meta['parameters'] = sum(p.numel() for p in net.parameters())
    return net, meta


def encode_partial(net, ids: torch.Tensor, active_layers: int,
                   layer_scales: list[float] | None = None) -> list[torch.Tensor]:
    """Forward only net.layers[:active_layers], returning intermediate hidden states."""
    if isinstance(net, TiedTrack1LM):
        x = rms(net.embedding[ids]) if (net.strict or net.residual_mode == 'rms') else net.embedding[ids]
        states = []
        for idx, layer in enumerate(net.layers[:active_layers]):
            sc = 1.0 if layer_scales is None else layer_scales[idx]
            if net.strict:
                x, _ = layer(x, net.prior)
            elif sc == 1.0:
                x, _ = layer(x, net.rope_cos, net.rope_sin, net.alibi, capture_attn=False)
            else:
                x_norm = layer.norm1(x)
                update, _ = layer._head_attention(x_norm, net.rope_cos, net.rope_sin, net.alibi, capture_attn=False)
                u = rms(x + (0.5 * sc) * rms(update))
                h = F.relu(u @ layer.up)
                x = rms(u + (0.35 * sc) * rms(h @ layer.down))
            states.append(x)
        return states
    if isinstance(net, t2a.PGDDualRailLM):
        xp, xn = t2a._joint_rms(net.emb_p[ids], net.emb_n[ids])
        states = []
        for layer in net.layers[:active_layers]:
            xp, xn, _ = layer(xp, xn, net.prior)
            states.append(torch.cat([xp, xn], -1))
        return states
    if isinstance(net, t2a.PGDCleanRailLM):
        xp, xn = t2a._joint_rms(net.emb_p[ids], net.emb_n[ids])
        states = []
        for idx, layer in enumerate(net.layers[:active_layers]):
            sc = 1.0 if layer_scales is None else layer_scales[idx]
            xp, xn, _ = layer(xp, xn, net.prior, layer_scale=sc)
            states.append(torch.cat([xp, xn], -1))
        return states
    raise TypeError(f'Unsupported model type for encode_partial: {type(net).__name__}')


@torch.no_grad()
def grow_layers_(net, old_n: int, new_n: int) -> None:
    """Near-function-preserving copy growth from old_n to new_n active layers."""
    delta = new_n - old_n
    if delta <= 0 or old_n < delta:
        raise ValueError(f'Invalid growth transition {old_n} -> {new_n}')
    for offset in range(delta):
        src = net.layers[old_n - delta + offset]
        dst = net.layers[old_n + offset]
        if isinstance(net, t2a.PGDCleanRailLM) and src.mlp_mode != dst.mlp_mode:
            src_sd = src.state_dict()
            dst_sd = dst.state_dict()
            if src.mlp_mode == 'unipolar' and dst.mlp_mode in ('bipolar', 'sparse_bipolar'):
                for k in dst_sd:
                    if k in src_sd:
                        dst_sd[k].copy_(src_sd[k])
                dst_sd['downs'].copy_(src_sd['w_down'])
                dst_sd['downc'].fill_(1e-4)
                dst.load_state_dict(dst_sd)
            elif src.mlp_mode in ('bipolar', 'sparse_bipolar') and dst.mlp_mode == 'unipolar':
                for k in dst_sd:
                    if k in src_sd:
                        dst_sd[k].copy_(src_sd[k])
                dst_sd['w_down'].copy_(src_sd['downs'].clamp_min(1e-4))
                dst.load_state_dict(dst_sd)
            else:
                dst.load_state_dict({k: v.clone() for k, v in src_sd.items()})
        else:
            dst.load_state_dict({k: v.clone() for k, v in src.state_dict().items()})
        if isinstance(net, TiedTrack1LM) and not net.strict:
            # Semi residual scaling is controlled via layer_scales (since rms cancels weight scaling).
            pass
        elif isinstance(net, t2a.PGDCleanRailLM):
            # CleanRail residual scaling is ramped smoothly via layer_scales (preserving learned gates).
            pass
        elif isinstance(net, t2a.PGDDualRailLM):
            dst.att_gate.fill_(0.08)
            dst.mlp_gate.fill_(0.08)
        else:
            raise TypeError(f'Unsupported growth target: {type(net).__name__}')
    net.constrain()
    t2a.assert_effective_nonneg(net)


def _exit_weights(active_layers: int) -> list[tuple[int, float]]:
    if active_layers <= 2:
        return [(active_layers - 1, 1.0)]
    if active_layers <= 4:
        return [(1, 0.15), (active_layers - 1, 1.0)]
    if active_layers <= 6:
        return [(1, 0.15), (3, 0.20), (active_layers - 1, 1.0)]
    if active_layers <= 8:
        return [(1, 0.12), (3, 0.16), (5, 0.20), (active_layers - 1, 1.0)]
    if active_layers <= 10:
        return [(1, 0.10), (3, 0.12), (5, 0.14), (7, 0.18), (active_layers - 1, 1.0)]
    return [(1, 0.08), (3, 0.10), (5, 0.12), (7, 0.14), (9, 0.18), (active_layers - 1, 1.0)]


def decoupled_layerskip_step(net, opt: torch.optim.Optimizer, batch: list[tuple[dict, list[int]]],
                             active_layers: int, use_layerskip: bool, smoothing: float = 0.0,
                             qa_weight: float = 2.0, layer_scales: list[float] | None = None) -> tuple[float, float]:
    """Single-forward decoupled update with optional LayerSkip auxiliary exit supervision."""
    dev = model_device(net)
    bx, by_lang, by_qa = t3.split_lang_qa_targets(batch, device=dev)
    v_lang = by_lang != -100
    v_qa = by_qa != -100
    exits = _exit_weights(active_layers) if use_layerskip else [(active_layers - 1, 1.0)]

    opt.zero_grad(set_to_none=True)
    states = encode_partial(net, bx, active_layers, layer_scales=layer_scales)

    loss_lang = torch.zeros((), device=dev)
    loss_lang_main = 0.0
    for idx_e, w in exits:
        lg = net.logits(states[idx_e][v_lang])
        le = F.cross_entropy(lg, by_lang[v_lang], label_smoothing=smoothing)
        loss_lang = loss_lang + w * le
        if idx_e == active_layers - 1:
            loss_lang_main = float(le.item())
    loss_lang.backward(retain_graph=bool(v_qa.any()))
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    g_lang = [p.grad.detach().clone() if p.grad is not None else None for p in net.parameters()]
    opt.zero_grad(set_to_none=True)

    loss_qa_main = 0.0
    if v_qa.any():
        loss_qa = torch.zeros((), device=dev)
        for idx_e, w in exits:
            lg = net.logits(states[idx_e][v_qa])
            lq = F.cross_entropy(lg, by_qa[v_qa], label_smoothing=smoothing)
            loss_qa = loss_qa + w * lq
            if idx_e == active_layers - 1:
                loss_qa_main = float(lq.item())
        loss_qa.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)

    for p, gp in zip(net.parameters(), g_lang):
        if p.grad is None:
            p.grad = gp
        elif gp is not None:
            p.grad.mul_(qa_weight).add_(gp)
        else:
            p.grad.mul_(qa_weight)
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
    opt.step()
    net.constrain()
    return loss_lang_main, loss_qa_main


@torch.inference_mode()
def evaluate_early_exits(net, val_recs, seen_mask: torch.Tensor, strict: bool) -> dict:
    """Evaluate even-depth exits (L2, L4, L6[, L8, ...]) on val_recs."""
    net.eval()
    dev = model_device(net)
    seen_mask = seen_mask.to(dev)
    drone_qa, _ = sampling.domain_qa(val_recs)
    out = {}
    for L in range(2, len(net.layers) + 1, 2):
        tot_ce = seen_ce = drone_ce = 0.0
        tot_n = seen_n = drone_n = 0
        for s0 in range(0, len(val_recs), 64):
            chunk = val_recs[s0:s0 + 64]
            bx, by = t2t.collate_records(chunk, device=dev)
            st = encode_partial(net, bx, L)[-1]
            if strict and float(st.min()) < 0.0:
                raise ValueError(f'Negative state at exit L{L}')
            lg = net.logits(st)
            if strict and float(lg.min()) < 0.0:
                raise ValueError(f'Negative logits at exit L{L}')
            pt = F.cross_entropy(lg.reshape(-1, c3.VOCAB), by.reshape(-1),
                                 ignore_index=-100, reduction='none').reshape_as(by)
            v = by != -100
            bv, pv = by[v], pt[v]
            m = seen_mask[bv]
            tot_ce += float(pv.sum())
            tot_n += int(v.sum())
            seen_ce += float(pv[m].sum())
            seen_n += int(m.sum())
            for r_idx, (rec, ids) in enumerate(chunk):
                if rec['source'] == 'domain_drone':
                    ln = len(ids)
                    drone_ce += float(pt[r_idx, :ln].sum())
                    drone_n += ln

        # Greedy drone QA at exit L.
        hits = 0
        for s0 in range(0, len(drone_qa), 64):
            chunk = drone_qa[s0:s0 + 64]
            max_ans = max(len(ids) - r['answer_start_tok'] for r, ids in chunk)
            max_p = max(r['answer_start_tok'] for r, _ in chunk)
            buf = torch.full((len(chunk), max_p + 1 + max_ans), c3.PAD, dtype=torch.long, device=dev)
            p_lens = []
            for idx_r, (r, ids) in enumerate(chunk):
                plen = r['answer_start_tok']
                buf[idx_r, 0] = c3.BOS
                buf[idx_r, 1:1 + plen] = torch.tensor(ids[:plen], dtype=torch.long, device=dev)
                p_lens.append(1 + plen)
            p_lens_t = torch.tensor(p_lens, dtype=torch.long, device=dev)
            idx_t = torch.arange(len(chunk), device=dev)
            preds = torch.full((len(chunk), max_ans), c3.PAD, dtype=torch.long, device=dev)
            max_p_len = max(p_lens)
            for k in range(max_ans):
                lens_t = p_lens_t + k
                st_k = encode_partial(net, buf[:, :max_p_len + k], L)[-1]
                nxt = net.logits(st_k[idx_t, lens_t - 1]).argmax(-1)
                preds[:, k] = nxt
                buf[idx_t, lens_t] = nxt
            preds_cpu = preds.cpu().tolist()
            for idx_r, (r, ids) in enumerate(chunk):
                hits += int(preds_cpu[idx_r][:len(ids) - r['answer_start_tok']] == list(ids[r['answer_start_tok']:]))

        out[f'L{L}'] = dict(
            overall_ppl=round(math.exp(tot_ce / max(1, tot_n)), 3),
            seen_tok_ppl=round(math.exp(seen_ce / max(1, seen_n)), 3),
            domain_drone_nll=round(drone_ce / max(1, drone_n), 4),
            domain_drone_qa=round(hits / max(1, len(drone_qa)), 4),
            drone_qa_selection=sampling.counts(drone_qa),
        )
    return out


def _active_for_step(step: int, total: int, grow_ls: bool, target_layers: int = 6) -> int:
    if not grow_ls:
        return target_layers
    if target_layers == 12:
        if step <= int(0.14 * total):
            return 2
        if step <= int(0.28 * total):
            return 4
        if step <= int(0.44 * total):
            return 6
        if step <= int(0.60 * total):
            return 8
        if step <= int(0.76 * total):
            return 10
        return 12
    if target_layers == 8:
        if step <= int(0.20 * total):
            return 2
        if step <= int(0.42 * total):
            return 4
        if step <= int(0.65 * total):
            return 6
        return 8
    if step <= int(0.25 * total):
        return 2
    if step <= int(0.55 * total):
        return 4
    return target_layers


def run_scale_arm(arm: str, seed: int = 101, steps: int = 1200, qa_weight: float = 2.0,
                  out_dir: Path | None = None, resume_from: str | Path | None = None,
                  lr: float | None = None, start_stage: int = 1, tag: str = '',
                  batch_mode: str = 'standard', smoothing: float | None = None,
                  device: str = 'auto') -> dict:
    if start_stage not in (1, 2, 3, 4):
        raise ValueError(f'Invalid start_stage: {start_stage}')
    if batch_mode not in ('standard', 'reasoning_boost'):
        raise ValueError(f'Unknown batch_mode: {batch_mode}')
    dev = resolve_device(device)
    configure_runtime(dev)
    target_dir = OUT if out_dir is None else Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = f'{arm}_{tag}_s{seed}' if tag else f'{arm}_s{seed}'
    res_path = target_dir / f'{stem}.json'
    pt_path = target_dir / f'{stem}.pt'
    if res_path.exists() and json.loads(res_path.read_text()).get('steps') == steps:
        print(f'[skip] {stem}', flush=True)
        return json.loads(res_path.read_text())

    tok = Tokenizer.from_file(str(c3.DATA / 'tokenizer.json'))
    train_recs = c3.load_stage_records('train', (1, 2, 3, 4))
    val_recs, selection = sampling.prepare_evaluation(train_recs, c3.load_stage_records('val'))
    seen_tok_ids = {tid for _, ids in train_recs for tid in ids}
    seen_mask = torch.zeros(c3.VOCAB, dtype=torch.bool)
    for tid in seen_tok_ids:
        if 0 <= tid < c3.VOCAB:
            seen_mask[int(tid)] = True

    pool = t3.CorpusV3FamilyPool(train_recs)
    flat_recs = list(pool.flat)
    rng = random.Random(seed + 4100 + (10000 if resume_from else 0))
    rng.shuffle(flat_recs)
    cal_batches = [t2t.collate_records(flat_recs[i:i + 48]) for i in range(0, min(len(flat_recs), 48 * 8), 48)]

    net, meta = build_scale_arm(arm, seed)
    if resume_from is not None:
        ck = torch.load(Path(resume_from), map_location='cpu', weights_only=False)
        net.load_state_dict(ck['weights'])
        t2a.assert_effective_nonneg(net)
        print(f'[resume] {stem} loaded {resume_from}', flush=True)
    net.to(dev)
    meta['device'] = str(dev)
    smoothing_val = float(meta['smoothing']) if smoothing is None else float(smoothing)
    meta['smoothing'] = smoothing_val
    grow_ls = bool(meta['grow_ls'])
    target_layers = int(meta['layers'])
    if meta['dim'] >= 256 and not meta['strict']:
        default_lr = 0.0025
    elif meta['dim'] >= 192 or (meta['strict'] and meta.get('d_rail', 0) >= 96):
        default_lr = 0.0030
    elif meta['dim'] == 128 and not meta['strict']:
        default_lr = 0.0035
    else:
        default_lr = 0.004
    peak_lr = default_lr if lr is None else float(lr)
    meta['start_stage'] = start_stage
    if batch_mode != 'standard':
        meta['batch_mode'] = batch_mode
    if resume_from is not None:
        meta['resume_from'] = str(resume_from)
    if tag:
        meta['tag'] = tag
    opt = torch.optim.AdamW(net.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.01)
    ctrl = t3.CurriculumController('smooth_curriculum', steps)
    if start_stage > 1:
        ctrl.stage = start_stage
        ctrl.prev_probs = t3.STAGE_TARGETS[start_stage]
        ctrl.unlock_step = 0

    active = target_layers if resume_from is not None else _active_for_step(1, steps, grow_ls, target_layers)
    layer_scales = [1.0] * target_layers
    grow_step_at: dict[int, int] = {}
    ramp_len = 60
    growth_events = []
    history = []
    start = time.monotonic()
    ll_sum = lq_sum = 0.0
    n_log = toks_seen = 0
    step_gap = max(200, steps // 10)
    log_steps = {1, 100, steps} | set(range(step_gap, steps, step_gap))

    for step in range(1, steps + 1):
        new_active = target_layers if resume_from is not None else _active_for_step(step, steps, grow_ls, target_layers)
        probs = ctrl.stage_probs(step)
        chunk = pool.sample_paired_batch(probs, step, rng, batch_mode=batch_mode)

        if new_active > active:
            bx_chk, by_chk = t2t.collate_records(chunk, device=dev)
            v_chk = by_chk != -100
            with torch.inference_mode():
                pre_loss = float(F.cross_entropy(net.logits(encode_partial(net, bx_chk, active, layer_scales)[-1][v_chk]), by_chk[v_chk], label_smoothing=smoothing_val))
                grow_layers_(net, active, new_active)
                if (isinstance(net, TiedTrack1LM) and not net.strict) or isinstance(net, t2a.PGDCleanRailLM):
                    for idx_g in range(active, new_active):
                        layer_scales[idx_g] = 0.08
                        grow_step_at[idx_g] = step
                post_loss = float(F.cross_entropy(net.logits(encode_partial(net, bx_chk, new_active, layer_scales)[-1][v_chk]), by_chk[v_chk], label_smoothing=smoothing_val))
            ev = dict(step=step, from_layers=active, to_layers=new_active,
                      pre_ce=round(pre_loss, 4), post_ce=round(post_loss, 4),
                      seconds=round(time.monotonic() - start, 2))
            growth_events.append(ev)
            print(f'[GROW {stem}] step={step} {active}L->{new_active}L pre={pre_loss:.4f} post={post_loss:.4f} t={ev["seconds"]}s', flush=True)
            active = new_active

        if grow_step_at:
            for idx_g, st0 in list(grow_step_at.items()):
                frac = min(1.0, (step - st0) / ramp_len)
                layer_scales[idx_g] = 0.08 + 0.92 * frac
                if frac >= 1.0:
                    del grow_step_at[idx_g]

        cur_lr = t3.lr_at(step, steps, peak_lr)
        opt.param_groups[0]['lr'] = cur_lr
        ll_val, lq_val = decoupled_layerskip_step(
            net, opt, chunk, active, grow_ls, smoothing=smoothing_val, qa_weight=qa_weight,
            layer_scales=layer_scales if ((isinstance(net, TiedTrack1LM) and not net.strict) or isinstance(net, t2a.PGDCleanRailLM)) else None,
        )
        ctrl.update_ema(lq_val)
        toks_seen += sum(len(ids) for _, ids in chunk)
        ll_sum += ll_val
        lq_sum += lq_val
        n_log += 1

        if step in log_steps:
            rec = dict(
                step=step, active_layers=active,
                lang_ce=round(ll_sum / n_log, 4), qa_ce=round(lq_sum / n_log, 4),
                lr=round(cur_lr, 6), stage_probs=[round(p, 3) for p in probs],
                tokens=toks_seen, seconds=round(time.monotonic() - start, 2),
            )
            history.append(rec)
            print(f'[T4C {stem}] step={step} L={active} l_ce={rec["lang_ce"]:.4f} q_ce={rec["qa_ce"]:.4f} t={rec["seconds"]}s', flush=True)
            ll_sum = lq_sum = 0.0
            n_log = 0

    t2a.assert_effective_nonneg(net)
    eval_res = t3.evaluate_track3(net, cal_batches, val_recs, tok, meta['strict'], seen_tok_ids=seen_tok_ids)
    exits = evaluate_early_exits(net, val_recs, seen_mask, meta['strict'])
    elapsed = round(time.monotonic() - start, 2)
    out_obj = dict(
        meta=meta, steps=steps, batch_size=t3.BATCH, smoothing=smoothing_val, qa_weight=qa_weight,
        peak_lr=peak_lr, tokens_seen=toks_seen, elapsed_seconds=elapsed,
        unlock_events=ctrl.unlock_events, growth_events=growth_events,
        history=history, selection=selection, eval=eval_res, early_exits=exits, torch=str(torch.__version__),
    )
    save_checkpoint(pt_path, meta, net)
    write_json(res_path, out_obj)
    pr = eval_res['probes']
    print(f'[DONE T4C {stem}] ppl={eval_res["overall_ppl"]} seen={eval_res["seen_tok_ppl"]} '
          f'rank={eval_res["l6_rank"]} drone={eval_res["domain_drone_nll"]} '
          f'bind={pr["binding"]["whole_families"]}/{pr["binding"]["families"]} '
          f'belief={pr["belief"]["whole_families"]}/{pr["belief"]["families"]} '
          f'math={pr["math_skills"]["exact"]}/{pr["math_skills"]["prompts"]} '
          f'exits={ {k:v["overall_ppl"] for k,v in exits.items()} } t={elapsed}s', flush=True)
    return out_obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--steps', type=int, default=None)
    parser.add_argument('--qa-weight', type=float, default=2.0)
    parser.add_argument('--resume-from', type=str, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--start-stage', type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--batch-mode', choices=('standard', 'reasoning_boost'), default='standard')
    parser.add_argument('--smoothing', type=float, default=None)
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()
    default_steps = 1500 if args.arm in ('t4_semi_w128_grow_ls', 't6_semi_w192_grow_ls', 't6_semi_w128_8L_grow_ls') else 1200
    steps = default_steps if args.steps is None else args.steps
    run_scale_arm(args.arm, seed=args.seed, steps=steps, qa_weight=args.qa_weight,
                  resume_from=args.resume_from, lr=args.lr, start_stage=args.start_stage,
                  tag=args.tag, batch_mode=args.batch_mode, smoothing=args.smoothing,
                  device=args.device)


if __name__ == '__main__':
    main()
