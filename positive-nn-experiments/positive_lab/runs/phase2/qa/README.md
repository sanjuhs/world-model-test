# Do answers follow the changed story?

Validation only. Each family has one fixed question and the same case-folded word counts across stories. The right answer changes. Social statements have four alternatives, other families have two. Every candidate comes from that family. The model receives no answer list or task label. A fixed question or word-count rule can solve at most one example per family and zero whole families.

| Subset | Prompts | Families | Blind choice ceiling |
|---|---:|---:|---:|
| all | 636 | 306 | 48.11% |
| easy | 424 | 212 | 50.00% |
| hard | 212 | 94 | 44.34% |
| comprehension_easy | 218 | 109 | 50.00% |
| comprehension_hard | 88 | 44 | 50.00% |
| social_easy | 206 | 103 | 50.00% |
| social_hard | 124 | 50 | 40.32% |

Easy means original skill levels 1–2. Hard means levels 3–4. A revision retains the original skill level even when packed in a later lesson. Compare the two sources separately because their challenge types and group sizes differ.

## Mean results across available seeds

Choice compares the total log probabilities of complete answers, with punctuation and EOS. A tie fails. Whole requires every changed story in a family correct. Exact checks every greedy decision over all 4,096 tokens along the gold prefix, including the end marker. One wrong token makes an exact answer impossible. Question-only keeps the same answer options for scoring but removes the story. The model never sees those options together.

| Branch | Model | Stage | Seeds | Choice | Whole | Exact | Whole exact | Question-only choice | Question-only exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| origin | C | 4 | 3 | 48.38% | 0.33% | 1.05% | 0.00% | 48.11% | 1.62% |
| fresh | C | 5 | 1 | 48.11% | 0.33% | 1.26% | 0.00% | 48.11% | 1.10% |
| replay | C | 5 | 1 | 47.64% | 0.00% | 0.31% | 0.00% | 48.11% | 1.73% |
| fresh | C | 6 | 1 | 47.96% | 0.00% | 2.67% | 0.00% | 48.11% | 2.04% |
| origin | signed | 4 | 3 | 47.96% | 0.65% | 2.25% | 0.11% | 48.11% | 0.37% |
| fresh | signed | 5 | 1 | 48.74% | 3.27% | 19.81% | 0.65% | 48.11% | 0.00% |
| replay | signed | 5 | 1 | 47.96% | 0.65% | 2.99% | 0.00% | 48.11% | 0.00% |
| fresh | signed | 6 | 1 | 48.90% | 3.59% | 26.26% | 2.29% | 48.11% | 0.79% |
| origin | tied_B | 4 | 3 | 48.11% | 0.22% | 1.47% | 0.00% | 48.11% | 1.68% |
| fresh | tied_B | 5 | 1 | 48.27% | 0.65% | 2.52% | 0.00% | 48.11% | 0.79% |
| replay | tied_B | 5 | 1 | 48.11% | 0.33% | 1.57% | 0.00% | 48.11% | 1.42% |
| fresh | tied_B | 6 | 1 | 48.27% | 0.65% | 3.77% | 0.00% | 48.11% | 0.63% |

## Whole families by skill and sensitivity to the edit

Switch is the fraction of context pairs where the winning answer changes, including wrong switches. Contrast measures how much the edit favors the appropriate answer. For each pair i and j, take the log odds of answer i against j on story i, subtract the same log odds on story j, and halve. Average over pairs within a family and then families. Positive values favor the intended direction even if the top answer stays fixed. The intervention changes input words or their order. It does not steer or identify neurons.

| Branch | Model | Stage | Comprehension easy | Comprehension hard | Social easy | Social hard | Switch | Contrast (nats) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| origin | C | 4 | 0.31% | 0.00% | 0.65% | 0.00% | 0.60% | -0.0031 |
| fresh | C | 5 | 0.00% | 2.27% | 0.00% | 0.00% | 0.65% | +0.0015 |
| replay | C | 5 | 0.00% | 0.00% | 0.00% | 0.00% | 1.36% | -0.0099 |
| fresh | C | 6 | 0.00% | 0.00% | 0.00% | 0.00% | 0.49% | +0.0018 |
| origin | signed | 4 | 0.61% | 0.76% | 0.97% | 0.00% | 2.07% | +0.0085 |
| fresh | signed | 5 | 1.83% | 0.00% | 7.77% | 0.00% | 5.56% | +0.1131 |
| replay | signed | 5 | 0.00% | 2.27% | 0.97% | 0.00% | 2.34% | +0.0088 |
| fresh | signed | 6 | 0.00% | 0.00% | 9.71% | 2.00% | 5.56% | +0.1174 |
| origin | tied_B | 4 | 0.00% | 0.00% | 0.00% | 1.33% | 0.73% | -0.0050 |
| fresh | tied_B | 5 | 0.00% | 0.00% | 1.94% | 0.00% | 0.98% | +0.0030 |
| replay | tied_B | 5 | 0.00% | 0.00% | 0.97% | 0.00% | 0.87% | -0.0100 |
| fresh | tied_B | 6 | 1.83% | 0.00% | 0.00% | 0.00% | 0.98% | +0.0006 |

## Per checkpoint

| Record | Choice | Whole | Exact | Easy whole | Hard whole |
|---|---:|---:|---:|---:|---:|
| [origin_signed_101_s4](origin_signed_101_s4.json) | 304/636 | 3/306 | 18/636 | 1.42% | 0.00% |
| [fresh_signed_101_s5](fresh_signed_101_s5.json) | 310/636 | 10/306 | 126/636 | 4.72% | 0.00% |
| [fresh_signed_101_s6](fresh_signed_101_s6.json) | 311/636 | 11/306 | 167/636 | 4.72% | 1.06% |
| [replay_signed_101_s5](replay_signed_101_s5.json) | 305/636 | 2/306 | 19/636 | 0.47% | 1.06% |
| [origin_signed_202_s4](origin_signed_202_s4.json) | 308/636 | 2/306 | 18/636 | 0.94% | 0.00% |
| [origin_signed_303_s4](origin_signed_303_s4.json) | 303/636 | 1/306 | 7/636 | 0.00% | 1.06% |
| [origin_C_101_s4](origin_C_101_s4.json) | 308/636 | 1/306 | 8/636 | 0.47% | 0.00% |
| [fresh_C_101_s5](fresh_C_101_s5.json) | 306/636 | 1/306 | 8/636 | 0.00% | 1.06% |
| [fresh_C_101_s6](fresh_C_101_s6.json) | 305/636 | 0/306 | 17/636 | 0.00% | 0.00% |
| [replay_C_101_s5](replay_C_101_s5.json) | 303/636 | 0/306 | 2/636 | 0.00% | 0.00% |
| [origin_C_202_s4](origin_C_202_s4.json) | 308/636 | 1/306 | 2/636 | 0.47% | 0.00% |
| [origin_C_303_s4](origin_C_303_s4.json) | 307/636 | 1/306 | 10/636 | 0.47% | 0.00% |
| [origin_tied_B_101_s4](origin_tied_B_101_s4.json) | 306/636 | 2/306 | 8/636 | 0.00% | 2.13% |
| [fresh_tied_B_101_s5](fresh_tied_B_101_s5.json) | 307/636 | 2/306 | 16/636 | 0.94% | 0.00% |
| [fresh_tied_B_101_s6](fresh_tied_B_101_s6.json) | 307/636 | 2/306 | 24/636 | 0.94% | 0.00% |
| [replay_tied_B_101_s5](replay_tied_B_101_s5.json) | 306/636 | 1/306 | 10/636 | 0.47% | 0.00% |
| [origin_tied_B_202_s4](origin_tied_B_202_s4.json) | 307/636 | 0/306 | 13/636 | 0.00% | 0.00% |
| [origin_tied_B_303_s4](origin_tied_B_303_s4.json) | 305/636 | 0/306 | 7/636 | 0.00% | 0.00% |

Origin is the shuffled v1 checkpoint. Every later stage adds roughly ten million tokens. Only compare fresh and replay at the same stage and on the same seeds. A mean over fewer than three seeds is provisional. These validation questions are reused at each checkpoint. A successful input swap can reflect template shortcuts. Exact match rejects paraphrases. The scores do not establish general reasoning or module isolation.

[Full metrics by task and level](summary.json) · [Scorer](../../../phase2_qa.py)
