# Two-proposal acceptance sensitivity for an 8B target

[Published inputs](sources.csv) · [Two-token rates](rates.csv) · [Draft metadata](metadata.csv) · [Simulation counts](samples.csv) · [System projections](results.csv)

**On ShareGPT, the published first two positions imply 2.26–2.39 tokens per verification, compared with the assumed 2.57.** Substituting those rates alone drops the 72-group 55 nm estimate from 152.56 to 135.02–142.22 tokens/s. At 48 groups, even the optimistic component goals give 95.36–100.51 tokens/s. The second range still assumes a tiny draft. No model or physical device was run in this study.

## What the published rates mean

[vLLM v0.32.0's metric code](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/spec_decode/metrics.py) increments every position before the first rejected token. With fixed draft length K, position zero counts proposals whose first token passes. Position one counts proposals whose **first two** pass. Divide the latter by the former to obtain the second conditional probability. The mean with a replacement or bonus token is one plus the sum of the cumulative rates. Truncating that sum at two positions gives the sensitivity here.

| Public workload | K | First | Both | Second given first | Two-position mean | Full mean |
|---|---:|---:|---:|---:|---:|---:|
| Synthetic reference | 2 | 85.00% | 72.25% | 85.00% | 2.5725 | 2.5725 |
| [Llama 3.1 8B EAGLE3, ShareGPT](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.34.0/vllm-neuron/docs/tutorials/tutorial-eagle3-speculative-decoding-llama-3-1.html) | 3 | 72.76% | 53.25% | 73.19% | 2.2601 | 2.64 |
| [Llama 3.1 8B DFlash, ShareGPT](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.34.0/vllm-neuron/docs/tutorials/tutorial-dflash-speculative-decoding.html) | 9 | 79.67% | 59.06% | 74.13% | 2.3873 | 3.88 |
| [Llama 3.1 8B DFlash, Sonnet](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/vllm-neuron/docs/tutorials/tutorial-dflash-speculative-decoding.html) | 9 | 97.23% | 96.57% | 99.32% | 2.9380 | 7.42 |
| [Qwen3 8B P-EAGLE, small training run](https://github.com/vllm-project/speculators/blob/af27a7418dab40dff1d8fbac5c932ba34aed4e2e/docs/user_guide/tutorials/train.md#p-eagle) | 4 | 40.84% | 10.84% | 26.54% | 1.5168 | 1.53 |

[The count check](evidence.py) uses all displayed positions. For each AWS percentage, exactly one integer count rounds to the reported value given the draft count. EAGLE3 gives 6,464, 4,731 and 3,390 successes across 8,884 drafts. Their sum equals all 14,585 accepted draft tokens. DFlash ShareGPT gives 4,840 and 3,588 at its first two positions out of 6,075 drafts. All nine sum to 17,480. Sonnet gives 878 and 872 out of 903, with all nine totaling 5,801. These are reconstructed counts from the published summaries. The Qwen training example provides rounded rates without draft counts.

AWS used 100 ShareGPT prompts, up to 256 output tokens, greedy sampling and Trainium 2. Maximum concurrency was two for EAGLE3 and one for DFlash. The older Sonnet benchmark used 50 prompts and a 512/128 input/output setting. Its very high acceptance is workload-specific. The Qwen result is a separate SpecBench sanity check after 5,000 training samples, five epochs and 80 prompts. The [earlier offline EAGLE3 tutorial](https://github.com/vllm-project/speculators/blob/f9e02f2f7a7926392ac788af5387dc6ed1293c7a/docs/user_guide/tutorials/train_eagle3_offline.md) gives training instructions without a comparable per-position table. No published server throughput is used here.

## Same synthetic player, different rates

The [P196 ledger](../arithmetic/account.py) keeps the same 2,048-token prefix, 512-token reply, 100M serial draft proxy, 16-bit KV, three positions per target pass, always-clocked arithmetic and 90% conversion. The 55 nm rows use random switching and the wide engine. The 48-group goal grants 0.070 pJ per stored bit, 0.080 pJ per raw bit and 0.20 pJ per local MAC. Those goals are unproven. The newer [issue schedules](../cadence/README.md) and predictive-node prices are separate.

| Prefix rates | 48 groups, goal tokens/s | p05 | Goal W | Replies ≥100 tokens/s and <1 W | 72 groups, 55 nm tokens/s | 55 nm W | 55 nm mJ/token |
|---|---:|---:|---:|---:|---:|---:|---:|
| 85% reference | 107.96 | 100.48 | 0.9958 | 3,941 / 4,096 | 152.56 | 5.008 | 32.83 |
| EAGLE3 ShareGPT | 95.36 | 88.49 | 0.9964 | 603 / 4,096 | 135.02 | 5.029 | 37.25 |
| DFlash ShareGPT | 100.51 | 93.34 | 0.9962 | 2,412 / 4,096 | 142.22 | 5.023 | 35.31 |
| DFlash Sonnet | 122.64 | 119.76 | 0.9951 | 4,096 / 4,096 | 172.89 | 4.983 | 28.82 |
| P-EAGLE sanity | 64.71 | 60.58 | 0.9977 | 0 / 4,096 | 92.03 | 5.075 | 55.15 |

None of the 75 combinations produced a reply meeting 150 tokens/s and <1 W together. Power changes little because a lower acceptance rate makes the system perform more work over a longer reply. The energy cost per delivered token rises.

[The sampler](prefixes.py) uses seed 5443. It initializes 20% of replies in a difficult state, with probabilities 0.90 of remaining difficult and 0.025 of becoming difficult per step. For first-token mean p, use d = min(0.4, p, 4(1−p)). Acceptance is p − d when difficult and p + d/4 otherwise. The second draw uses the conditional rate after first success. This preserves the prior synthetic burst process. Its temporal correlation is assumed. Success on both positions makes one serial catch-up due next pass. The last full verification can overshoot by up to two tokens. Only 512 are credited. The independent recurrence over position and state predicts 227.05 and 214.96 passes for the two ShareGPT rows. The 4,096-trial means are 227.02 and 215.08. The p05 and deadline counts describe synthetic variability only.

## How much room remains for the draft?

The [Red Hat EAGLE3 configuration](https://huggingface.co/RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3/blob/e888bb8aeacf3f5bd831d4ad44c73a01888b0b4c/config.json) has one 4,096-wide layer and a 32,000-token draft vocabulary. Its [file metadata](https://huggingface.co/api/models/RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3/revision/e888bb8aeacf3f5bd831d4ad44c73a01888b0b4c) counts 950,026,240 BF16 elements. The [DFlash configuration](https://huggingface.co/z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat/blob/d3af30def9601abdd10810aba220d692f0e803f0/config.json) specifies five 4,096-wide layers and a ten-position block. Its [metadata](https://huggingface.co/api/models/z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat/revision/d3af30def9601abdd10810aba220d692f0e803f0) counts 1,048,626,432 BF16 elements. These revisions are size references. The AWS reports do not pin the exact hashes. Stored tensors do not directly give per-step work. [DFlash](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/vllm-neuron/docs/design/speculation/dflash_speculative_decoding_design.html) borrows target components and evaluates positions jointly. Changing block length may also change acceptance. No evidence here establishes those rates on a W4 target with the proposed 100M draft.

For the 48-group DFlash ShareGPT substitution, only **0.0801 mJ extra rail energy per verification at unchanged duration** fits 1 W. Separately, only **0.1202 ms extra per verification** fits 100 tokens/s on average. For a serial proxy, each extra million dense parameters costs 0.002325 mJ per draft call at 4.25 bits, 0.5 pJ/bit and 0.2 pJ/MAC. The corresponding 1,024 Gbit/s transfer takes 0.00415 ms. Applying two calls plus observed catch-ups gives independent margins of 13.3M extra parameters on energy or 11.2M on time. Negative values in [results.csv](results.csv) represent deficits. These are one-variable budget tests. A larger architecture changes activation costs, execution, sharing, quality and latency together.

## Reproduce

Run `sh verify.sh` offline with Python 3 and NumPy. It reconstructs position counts, compares seeded event masks to the ledger, replays 75 cases and checks the 15 matching control rows. Run `python3 -B evidence.py --save` and `python3 -B price.py --save` to regenerate. Optionally run `python3 -B metadata.py` for pinned public JSON checks with curl. The scripts never request weights or prompts. In another experiment pass `p=(p_first,p_second_given_first)` from [rates.csv](rates.csv) to the ledger. The second argument must be conditional.
