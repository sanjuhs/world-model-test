# How often must the answer change?

V2 wave one contains **33,698 answer decisions among 10,000,536 training targets (0.337%)**. Each QA suffix has exactly one position where the same answer prefix allows a different next token in its family. Other tokens can also teach the task. This count alone cannot establish why a model succeeds or fails.

| Target type | Wave 1 | V2 validation |
|---|---:|---:|
| QA prompts | 1,625,778 | 41,884 |
| Answers through punctuation and EOS | 124,350 | 2,803 |
| Answer content excluding the final period and EOS | 56,954 | 1,531 |
| Next-token decisions between family members | 33,698 | 636 |

Rows overlap. The suffix includes the content and the decision. Grounded and math text use ordinary language modeling. Only social and comprehension have QA labels.

## What information distinguishes the answers?

All 16,648 training families contain equal-length prompts with identical token multisets and the same question. 16,447 have two answers and 201 have four. The first answer token is shared in 6,409 training and 160 validation families. A fixed answer for each question cannot solve a whole family. Predicting all variants requires sensitivity to token order, though a template shortcut could suffice.

| Split | Changed pairs | Median distance | Range | Unequal suffix lengths |
|---|---:|---:|---:|---:|
| Wave 1 | 17,653 | 22 | 13–98 | 4,246 |
| V2 validation | 366 | 28 | 13–105 | 129 |

Distance is the token-index difference from the last changed prompt token to the first changed answer token. The last eight inputs match at every such decision. Complete candidate likelihood can favor shorter answers. Each four-way family contributes six overlapping pairs.

## How concentrated is the supervision?

Of 7,002 updates, 4,187 (59.8%) have no QA and 3 contain only QA. Only 63 changed pairs have both rows in the same minibatch. The contrast objective gets alternatives by family ID across batches.

| Added coefficient | Corpus | Mean per step | Mean when active | 95th percentile | Maximum | Top 10% share |
|---|---:|---:|---:|---:|---:|---:|
| Answer, 9A/N | 0.1119 | 0.1348 | 0.3354 | 0.5016 | 0.7606 | 38.1% |
| Contrast, 30Q/N | 0.1011 | 0.1233 | 0.3068 | 0.4747 | 0.6145 | 38.9% |

A counts answer-suffix targets, Q counts questions and N counts all scored targets. Each coefficient multiplies the corresponding mean auxiliary loss. The corpus column pools tokens before division. The step columns weight each batch equally. The top decile is computed separately for each coefficient. Actual gradient magnitudes can differ.

## How often did training include the expected answers?

| Training QA | Validation QA | Questions seen | Answers seen | Pairs with both answers seen | Pairs with neither |
|---|---|---:|---:|---:|---:|
| All v1 | v1 | 269/3,088 | 2,412/3,088 | 139/139 | 0/139 |
| All v1 | v2 | 38/636 | 189/636 | 126/366 | 207/366 |
| V2 wave 1 | v1 | 16/3,088 | 295/3,088 | 33/139 | 106/139 |
| V2 wave 1 | v2 | 96/636 | 585/636 | 338/366 | 23/366 |

Seen means an exact question or answer string appears somewhere in the corresponding training QA. The string may also appear in prose or be composed from familiar tokens. The v1 benchmark restricts swaps to equal prompt lengths. Only statement classification has both v1 labels represented among v2 QA outputs. Task and output coverage are confounded. A shift in the answers expected can depress v1 scores, while most v2 pairs reuse both answers.

## Integrity checks

Each QA record matched its packed targets and a single causal window. All 35,306 alternatives fit within 128 positions. These require 1,904,716 additional input positions (2,027,726 with padding), including 129,978 scored distractor targets. Both training objectives were checked against incremental next-token scoring on an untrained decoder. The checks cover a full-length alternative, unequal answers with a common first token, and mixed two-way and four-way cases. Maximum absolute error was 9.6e-07. No weights were trained.

[Detailed counts and hashes](results.json) · [Matched transfer analysis](TRANSFER.md) · [Code](../../../phase15_audit.py) · [Protocol](../../../PHASE15.md)

    .venv/bin/python -B -m positive_lab.phase15_audit
