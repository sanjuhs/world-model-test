# Can a fully nonnegative model retrieve the right item?

**Tied B passed 5/5 runs** on the original fixed-length task. Its median paired score was 99.9%. The original B passed 2/5. This exploratory experiment reuses the original noun split and seeds. It is separate from the [new split and varied layouts](../../TYING.md).

## Paired retrieval

Each of 1,000 test pairs swaps two owners, holds both items and the question fixed, and requires both answers to be correct. All predictions use the full 50-word vocabulary. A strong seed scores at least 90% on pairs and 95% on the 2,000 individual prompts. The [original decision rule](../../PROTOCOL.md) requires four strong seeds out of five for repeatability. The table gives medians across all seeds and a range for the paired score.

| Model | Strong | Accuracy | Paired | Paired range | No attention, paired | No MLP, paired |
|---|---:|---:|---:|---:|---:|---:|
| signed | 5/5 | 99.90% | 99.80% | 92.40%–100.00% | 0.00% | 99.90% |
| B | 2/5 | 50.00% | 0.50% | 0.00%–99.20% | 0.00% | 0.20% |
| C | 5/5 | 100.00% | 100.00% | 99.90%–100.00% | 0.00% | 100.00% |
| tied_B | 5/5 | 99.95% | 99.90% | 99.50%–100.00% | 0.00% | 99.90% |
| tied_signed | 5/5 | 100.00% | 100.00% | 99.90%–100.00% | 0.00% | 100.00% |

Removing every attention update takes tied B to zero paired accuracy. Silencing all feedforward units after training leaves 99.5%–100.0% paired. Attention is necessary for this result. The feedforward competition could still have helped optimization. Its contribution during training would take a separate retraining study.

## Change the question

Each of 1,892 distinct test stories must pass both owner questions in both clause orders. These four-way scores use one vote per story, so they have a different denominator from the paired scores. The table gives five-seed medians. Training always used 14 tokens and the question “Item kept by NAME”. The last column removes “kept” but preserves the original relative distances as a diagnostic.

| Model | 14 original | 14 the Item by | 13 kept by | 13 Item by | 12 by | 11 name only | 13 Item by, restored distances |
|---|---:|---:|---:|---:|---:|---:|---:|
| signed | 99.74% | 99.74% | 94.93% | 94.87% | 49.52% | 44.45% | 99.74% |
| B | 5.71% | 6.03% | 0.00% | 0.00% | 0.00% | 0.00% | 5.71% |
| C | 100.00% | 96.99% | 0.11% | 0.05% | 0.00% | 0.00% | 100.00% |
| tied_B | 99.95% | 99.15% | 0.00% | 0.00% | 0.00% | 0.00% | 99.95% |
| tied_signed | 100.00% | 100.00% | 65.96% | 65.96% | 0.00% | 0.21% | 100.00% |

Tied B scored 99.95% on the original four-way test, 0.00% after deleting “kept”, and 99.95% when we restored the original relative distances. This control tests sensitivity to spacing. It cannot establish transfer to arbitrary prompts.

## Every seed

The two ablations report paired accuracy. The last four columns report four-way success with one question form at each length.

| Model | Seed | Individual | Paired | No attention | No MLP | 14 original | 13 Item by | 12 by | 11 name only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| signed | 17 | 99.90% | 99.80% | 0.00% | 99.90% | 99.74% | 94.87% | 54.39% | 47.99% |
| signed | 29 | 95.90% | 92.40% | 0.00% | 91.60% | 89.22% | 65.70% | 20.08% | 21.19% |
| signed | 41 | 100.00% | 100.00% | 0.00% | 100.00% | 99.89% | 97.73% | 49.52% | 44.45% |
| signed | 53 | 99.95% | 99.90% | 0.00% | 99.90% | 99.79% | 83.19% | 46.35% | 19.82% |
| signed | 67 | 99.85% | 99.70% | 0.00% | 98.40% | 99.58% | 98.68% | 83.72% | 69.03% |
| B | 17 | 50.00% | 0.50% | 0.00% | 0.20% | 4.44% | 0.00% | 0.00% | 0.00% |
| B | 29 | 49.85% | 0.00% | 0.00% | 0.10% | 3.65% | 0.00% | 0.00% | 0.05% |
| B | 41 | 98.30% | 96.60% | 0.00% | 96.40% | 96.19% | 0.00% | 0.00% | 0.21% |
| B | 53 | 99.60% | 99.20% | 0.00% | 99.10% | 98.94% | 0.00% | 0.00% | 0.00% |
| B | 67 | 50.00% | 0.10% | 0.00% | 0.00% | 5.71% | 0.00% | 0.00% | 0.00% |
| C | 17 | 99.95% | 99.90% | 0.00% | 99.90% | 99.95% | 0.05% | 0.00% | 0.00% |
| C | 29 | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.05% |
| C | 41 | 100.00% | 100.00% | 0.00% | 99.90% | 100.00% | 0.48% | 0.00% | 0.05% |
| C | 53 | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 0.11% | 0.00% | 0.00% |
| C | 67 | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% |
| tied_B | 17 | 99.95% | 99.90% | 0.00% | 99.90% | 99.95% | 0.00% | 0.00% | 0.00% |
| tied_B | 29 | 99.75% | 99.50% | 0.00% | 99.50% | 99.10% | 0.00% | 0.00% | 0.00% |
| tied_B | 41 | 99.95% | 99.90% | 0.00% | 99.50% | 99.95% | 0.00% | 0.00% | 0.00% |
| tied_B | 53 | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% |
| tied_B | 67 | 100.00% | 100.00% | 0.00% | 99.90% | 99.95% | 0.00% | 0.00% | 0.00% |
| tied_signed | 17 | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 72.62% | 0.00% | 0.11% |
| tied_signed | 29 | 100.00% | 100.00% | 0.00% | 99.90% | 100.00% | 78.91% | 0.00% | 0.42% |
| tied_signed | 41 | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 65.96% | 1.00% | 0.16% |
| tied_signed | 53 | 99.95% | 99.90% | 0.00% | 99.90% | 99.95% | 23.94% | 0.00% | 0.21% |
| tied_signed | 67 | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 45.67% | 0.00% | 0.21% |

## What changed

Tied B starts from C’s initialization. Each block shares query and key weights, applies a nonnegative Gram transform to combined values, and uses a feedforward matrix and its transpose. Tied B replaces C’s signed threshold subtraction with B’s squared activation divided by 0.5 plus the sum of squares in each group of eight. Tied signed uses the same ties with signed factors and ordinary ReLU.

The tied models allocate 240 feedforward units per layer. Untied B has 96. Every model has 41,720 parameters. Tying, parameter allocation and initialization change together in the comparison to B. Tied signed also succeeds, so the data support the feasibility of nonnegative inference while leaving its specific benefit unresolved.

For tied B, all learned weights are projected to be nonnegative. Scores, states, divisors and outputs are nonnegative. Masked attention entries can be zero. The script checks finite parameter values and monitors floating tensor outputs of PyTorch operations during all 2,000 ordinary test prompts per tied B checkpoint. The JSON includes observed ranges by operation. Losses, gradients and optimizer updates use signed arithmetic. The nonnegative claim concerns the model’s forward computation.

## Reproduce

We reused signed, B and C from [the primary checkpoints](../primary48). The two new arms use [the original trainer](../../run.py) with [the tied constructors](../../tying.py). Each seed draws the same 64 training indices per step with replacement from 20,000 prompts for 600 AdamW steps at 0.007. Models have two layers, two heads, width 48 and only a final answer loss. All results use the last checkpoint. The original C retains its original training calibration. Evaluation freezes every model.

From the project root run the following command. Unchanged tied checkpoints are reused.

```sh
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B -m positive_lab.tied_primary
```

[Raw metrics and hashes](results.json) · [Driver](../../tied_primary.py)
