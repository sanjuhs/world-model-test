# Earlier context and training order in 15 frozen models

The [original audit by Gemini Neon](https://github.com/sanjuhs/world-model-test/blob/d2bddf8/positive-nn-experiments/gemini_context_v2/REPORT.md) compared five model and training combinations at seeds 101, 202 and 303. The [archived results](results.json) cover eight-layer, width-64 checkpoints using corpus v1 validation. The suffix controls use the first training shard. The test split stays separate.

## Corrected findings

- **Training order.** Mixing lessons reduced C's mean validation loss from 4.4631 to 4.4214 nats per target. Two seeds improved and one worsened. The gain is clearest on prose and lessons 1–3. Writing and the fourth lesson became harder.
- **Context.** C benefited less than signed models from preserving older context in the prefix probes. For C, the gain from preserving everything before the last token increased by 0.0495 nats with mixed training. Gains before the last four and eight tokens fell slightly. Those comparisons use 189,920, 91,074 and 45,429 targets. They cannot isolate a benefit at distances 2–4. That would require matched targets and permutations across cutoffs.
- **Attention.** In the archived statistics for layers 2–8, mean attention at distance ≥9 excluding key zero spans 34.2–78.6% across the two C groups and tied B, and 27.5–69.6% across the two signed groups. The original lower bounds of 50% and 57% overstated consistency. The low effective rank of C's attention updates suggests a mechanism worth testing. Vary query/key tying and distance bias independently before drawing a causal conclusion.
- **Interventions.** Uniformly redistributing attention at distances ≥5 increased loss by 0.148–0.193 nats in C and 0.540–0.587 nats in signed models. Hard truncation changes both the information available and the size of the update. Its effect alone cannot identify the mechanism.

### Rechecking beginning-of-sequence attention

The original code treated key zero as the beginning-of-sequence token (BOS) in every window. The 600 records yielded **662 windows**, including **62 continuation windows** with ordinary content at position zero. These account for 1,941 of 38,321 scored targets. In all, 32,921 scored targets were at position 9 or later.

The [corrected replay](bos_recheck.json) checks all 15 checkpoint hashes against the archive and verifies the unchanged clean and four-token baselines. The table shows mean increases in cross-entropy across three seeds. The corrected intervention uses the actual BOS token ID. It preserves the only legal key at positions zero and one.

| Group | Remove key zero | Remove BOS | Last four plus key zero | Last four plus BOS |
|---|---:|---:|---:|---:|
| Growing C | +0.02396 | +0.02391 | +0.92189 | +0.92170 |
| Mixed C | −0.00525 | −0.00532 | +1.04263 | +1.04126 |
| Growing signed | +0.12833 | +0.12853 | +1.27157 | +1.28214 |
| Mixed signed | +0.13859 | +0.13857 | +1.19889 | +1.20906 |
| Tied B | +0.08159 | +0.08110 | +0.83331 | +0.83092 |

The correction changes these averages by at most 0.011 nats. Removing BOS still affects signed models more than C in these runs. On continuation windows, removing BOS leaves the clean predictions unchanged and allowing BOS alongside the last four tokens preserves the four-token baseline.

### Rechecking the attention ranges

With the corrected token mask, the fraction of attention on non-BOS tokens at least nine positions away ranges from **34.3% to 78.7%** for C and tied B and **27.5% to 69.6%** for the signed groups. These ranges use the 32,921 targets at position ≥9 and take the minimum and maximum over layers 2–8 and training groups after averaging heads and seeds.

We also measured content and positional logits on the same allowed keys per query. Across those layer and group means, content variance ranged from 0.58 to 2.27 for C and tied B and from 4.10 to 9.29 for signed models. Content and bias covariance ranged from −0.064 to +0.168 and −0.074 to +0.062 respectively. The [recorded moments](bos_recheck.json) support the observation of lower content variation. The design still leaves the effect of query/key tying unresolved.

The remaining tables describe the original measurements. See the [wider review](../EARLIER_REVIEW.md) for implications for the other experiments.

---

## 1. Validation & Matched-Prefix Summary (All 4,225 Validation Records, 256,834 Targets)

All 8 `val_{1..4}.{bin,jsonl}` hashes matched `manifest.json`. All 15 checkpoints passed forward parity (`max |Δlogit| < 1e-4`), exact `growing64` parity against frozen `context_check` and `long_context` (`< 1e-4`), exact `0.0` stage-1 train suffix-control gains (`last-1/4/8`), and exact `0.0` `noop_mask` counterfactual ΔCE.

| Group (3 seeds) | Full Val CE (PPL) | L1 / L2 / L3 / L4 CE | `lm` / `qa` / `writing` CE | `last-1` Gain | `last-4` Gain | `last-8` Gain |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: |
| **`growing64:C`** | 4.4631 (86.83) | `4.645 / 4.442 / 4.392 / 4.374` | `3.816 / 4.888 / 4.972` | 0.2653 | 0.0410 | 0.0039 |
| **`mixed64:C`** | **4.4214 (83.30)** | `4.572 / 4.326 / 4.324 / 4.464` | `3.677 / 4.886 / 5.310` | **0.3148** | 0.0335 | 0.0033 |
| *Paired Δ (`mix - grow` C)* | *-0.0418 (2/3)* | *-0.073 / -0.116 / -0.068 / +0.090* | *-0.139 / -0.001 / +0.338* | *+0.0495 (3/3)* | *-0.0075 (0/3)* | *-0.0006 (2/3)* |
| **`growing64:signed`** | 3.9804 (53.54) | `4.256 / 3.940 / 3.827 / 3.898` | `2.905 / 4.682 / 4.868` | 0.9524 | 0.2856 | 0.1835 |
| **`mixed64:signed`** | **3.9546 (52.19)** | `4.218 / 3.904 / 3.750 / 3.946` | `2.824 / 4.685 / 4.977` | **0.9744** | 0.2856 | 0.1789 |
| *Paired Δ (`mix - grow` signed)* | *-0.0258 (3/3)* | *-0.038 / -0.036 / -0.077 / +0.048* | *-0.081 / +0.003 / +0.109* | *+0.0220 (3/3)* | *+0.0000 (1/3)* | *-0.0046 (1/3)* |
| **`tied64:tied_B`** | 4.6303 (102.66) | `4.873 / 4.604 / 4.526 / 4.519` | `3.825 / 5.160 / 5.237` | 0.2511 | 0.0500 | 0.0208 |

*Per-seed full-val CE:* `growing64:C` `4.519 / 4.444 / 4.427`; `mixed64:C` `4.415 / 4.483 / 4.366`; `growing64:signed` `3.987 / 3.984 / 3.970`; `mixed64:signed` `3.924 / 3.971 / 3.969`; `tied64:tied_B` `4.570 / 4.633 / 4.688`.

---

## 2. Layer-by-Layer Attention & Representation Geometry (Stratified 600-Record Sample, `pos >= 9`)

The first 150 records per lesson yield 600 records, 662 windows, 38,321 targets and 32,921 targets at positions ≥9. Values average three seeds and both heads per layer. The archived scale proxy squares the mean standard deviations of content and positional logits and compares their magnitudes. It omits covariance and cannot measure the share of variance explained by content. New runs compute both variances and their covariance on the same allowed keys for each query.

| Group | Layer | Exit CE | `d=1` | `d=2–4` | `d=5–8` | `d>=9` (excluding key zero) | Key zero | `KL(a\|\|bias)` | `stdC / stdB` | Scale proxy | `xCos` | `attCos` | `xRank` | `attRank` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **`growing64:C`** | L1 | 5.065 | .257 | .301 | .142 | .294 | .006 | 0.733 | `1.50 / 1.21` | 60.5% | .713 | .846 | 22.0 | 10.3 |
| | L2–4 | 4.532 | .043 | .033 | .291 | .599 | .034 | 0.165 | `0.72 / 2.05` | **11.6%** | .851 | **.999** | 20.9 | **1.5** |
| | L5–6 | 4.400 | .016 | .099 | .147 | .689 | .050 | 0.293 | `0.92 / 1.69` | 23.0% | .889 | **1.000** | 19.4 | **2.0** |
| | L7–8 | 4.436 | .023 | .047 | .162 | .733 | .036 | 0.411 | `1.11 / 1.17` | 48.5% | .895 | **1.000** | 17.6 | **3.3** |
| **`mixed64:C`** | L1 | **4.826** | .299 | .247 | .118 | .328 | .009 | 0.776 | `1.54 / 1.16` | 63.7% | .709 | .854 | 20.4 | 8.5 |
| | L2–4 | **4.385** | .038 | **.148** | .299 | .486 | .029 | 0.203 | `0.77 / 1.94` | **14.1%** | .844 | **.998** | 21.1 | **1.9** |
| | L5–6 | **4.325** | .063 | .089 | .186 | .625 | .039 | 0.385 | `1.04 / 1.74` | 26.4% | .877 | **1.000** | 21.4 | **3.7** |
| | L7–8 | 4.410 | .015 | .049 | .142 | .760 | .036 | 0.462 | `1.11 / 1.02` | 54.0% | .872 | **1.000** | 19.7 | **4.6** |
| **`growing64:signed`** | L1 | 4.502 | .202 | .179 | .129 | .460 | .030 | 1.506 | `2.30 / 0.70` | **91.5%** | .212 | .492 | 32.8 | **12.7** |
| | L2–4 | 4.043 | .103 | .166 | .155 | .509 | .066 | 1.266 | `2.17 / 0.77` | **87.7%** | .249 | .873 | 29.7 | **14.0** |
| | L5–6 | 3.956 | .024 | .085 | .150 | .639 | .103 | 1.214 | `2.21 / 0.48` | **94.9%** | .236 | .992 | 26.8 | **12.0** |
| | L7–8 | 3.882 | .028 | .089 | .131 | .683 | .070 | 1.189 | `2.44 / 0.35` | **98.0%** | .266 | .989 | 21.4 | 7.6 |
| **`mixed64:signed`** | L1 | 4.469 | .177 | .182 | .136 | .480 | .025 | 1.499 | `2.22 / 0.67` | **91.6%** | .218 | .479 | 33.5 | **12.5** |
| | L2–4 | 4.071 | .090 | .177 | .150 | .467 | .115 | 1.257 | `2.13 / 0.81` | **86.3%** | .256 | .895 | 30.7 | **11.5** |
| | L5–6 | 3.965 | .017 | .072 | .127 | .645 | .139 | 1.116 | `2.31 / 0.53` | **94.5%** | .244 | .995 | 28.7 | **10.3** |
| | L7–8 | 3.876 | .015 | .056 | .077 | .587 | .267 | 1.270 | `2.50 / 0.36` | **97.6%** | .268 | .996 | 23.8 | 6.1 |
| **`tied64:tied_B`** | L1 | 5.367 | .230 | .209 | .118 | .429 | .014 | 0.910 | `1.60 / 0.99` | 72.5% | .600 | .725 | 20.3 | 7.3 |
| | L2–4 | 4.765 | .018 | .084 | .153 | .712 | .032 | 0.423 | `1.19 / 1.51` | **39.3%** | .774 | .951 | 12.1 | **1.9** |
| | L5–6 | 4.753 | .008 | .063 | .154 | .730 | .047 | 0.353 | `1.03 / 1.77` | **26.8%** | .821 | .991 | 11.3 | **1.6** |
| | L7–8 | 4.698 | .149 | .130 | .146 | .565 | .011 | 0.611 | `1.40 / 1.45` | 48.4% | .838 | .989 | 9.5 | **1.6** |

*(Exact per-layer rows for all 8 layers and per-head breakdowns are in `results.json`.)* Note that `growing64:C` and `mixed64:C` both reach their best exit CE at **layer 5** (`4.393` and `4.287`) and regress slightly at layers 6–8 (`4.436` / `4.416`), whereas `signed` keeps improving through layer 7 (`3.808` / `3.811`).

---

## 3. Frozen Causal Counterfactual Interventions (600-Record Stratified Sample, 38,321 Targets)

Entries show mean $\Delta\text{CE}$ (`intervention - clean`, in nats; positive = worse) across 3 seeds, followed by the matched-prefix gain (`last-1 / last-4` on the same 600-record sample) remaining under the intervention.

| Intervention | `growing64:C` ΔCE | `mixed64:C` ΔCE | `growing64:signed` ΔCE | `mixed64:signed` ΔCE | `tied64:tied_B` ΔCE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `noop_mask` (null control) | **0.0000** | **0.0000** | **0.0000** | **0.0000** | **0.0000** |
| `zero_content` (bias-only attn) | +0.552 | +0.546 | **+1.233** | **+1.145** | +0.489 |
| `zero_bias` (content-only attn) | +0.379 | +0.419 | +0.504 | +0.458 | +0.326 |
| `avg_earlier_ge5` (uniform on `d>=5`) | **+0.193** | **+0.148** | **+0.587** | **+0.540** | **+0.174** |
| `horizon_d8` (mask `d>=9`) | +0.300 | +0.352 | +0.944 | +1.000 | +0.319 |
| `horizon_d4` (mask `d>=5`) | +0.667 | +0.701 | +2.002 | +2.115 | +0.740 |
| `horizon_d4_plus_bos` (`d<=4` or key zero) | **+0.922** | **+1.043** | **+1.272** | **+1.199** | +0.833 |
| `horizon_d1` (keep `d==1` only) | +1.999 | +1.774 | +5.319 | +5.213 | +2.245 |
| `no_bos` (mask `pos=0` for `t>=2`) | +0.024 | -0.005 | +0.128 | +0.139 | +0.082 |
| `no_attention` (all 8 layers) | +2.754 | +2.001 | +2.845 | +2.581 | +5.260 |
| `no_attention_early_1_4` | +1.349 | +1.225 | **+4.116** | **+3.452** | +1.898 |
| `no_attention_late_5_8` | +0.645 | +0.418 | +0.409 | +0.544 | +1.519 |
| `no_mlp` (all 8 layers) | **+3.387** | **+3.404** | +1.829 | +2.411 | **+15.488** |

**Sample Matched-Prefix Gains (`last-1` / `last-4`) Under Key Interventions:**
- `clean`: `grow:C` `0.312 / 0.055` | `mix:C` `0.365 / 0.046` | `grow:signed` `1.007 / 0.269` | `mix:signed` `1.016 / 0.274` | `tied_B` `0.281 / 0.047`
- `zero_content`: `grow:C` `0.161 / 0.004` | `mix:C` **`0.228 / 0.004`** | `grow:signed` `0.409 / 0.020` | `mix:signed` `0.360 / 0.022` | `tied_B` `0.141 / 0.012`
- `zero_bias`: `grow:C` `0.124 / 0.032` | `mix:C` `0.122 / 0.026` | `grow:signed` `0.552 / 0.207` | `mix:signed` `0.596 / 0.218` | `tied_B` `0.135 / 0.035`
- `avg_earlier_ge5`: `grow:C` `0.234 / 0.021` | `mix:C` `0.295 / 0.012` | `grow:signed` `0.666 / 0.042` | `mix:signed` `0.642 / 0.050` | `tied_B` `0.202 / 0.011`
- `no_attention`: exact **`0.000 / 0.000`** across every checkpoint (verifying all earlier-context gain flows through attention).

---

## 4. Reproduce the comparison

Start in `positive-nn-experiments/` with the [project dependencies](../../README.md#quick-start). The optional context restore includes the additional mixed-training checkpoints. The focused replay checks the archived baselines and writes a separate result. The full analysis also computes prefix probes and other interventions. Use a fresh output filename when repeating a run.

```bash
python -B restore_artifacts.py --context
python -B gemini_context_v2/recheck_bos.py --out bos_replay.json
python -B gemini_context_v2/analyze_context.py --sample-per-stage 150
```

The full analysis defaults to `results_bos_v2.json` beside the [analysis script](analyze_context.py). The [original results](results.json) remain available for comparison.
