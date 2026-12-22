# Does removing the second layer's distance preference improve transfer?

This exploratory test follows the [question-length study](../distance/summary.json). It reuses its test stories and seeds. We chose the intervention after seeing the earlier failures, so the evidence calls for confirmation with new data.

## Results

Median all-four accuracy across seeds 17, 29, 41, 53 and 67. The two rightmost columns also show the minimum and maximum. The reference is a fresh single-thread run using the same question schedule as the other arms.

| Model | Distance setting | Original 14 | Trained 13 | Novel 13 | Novel 14 | Unseen 12 | Unseen 11 |
|---|---|---:|---:|---:|---:|---:|---:|
| C | Reference | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% (0.00%–0.00%) | 0.00% (0.00%–0.05%) |
| C | No second-layer bias | 100.00% | 100.00% | 100.00% | 99.10% | 27.96% (22.20%–57.03%) | 0.16% (0.00%–35.57%) |
| C | Shared long offsets | 2.75% | 2.27% | 0.00% | 0.00% | 0.00% (0.00%–0.00%) | 0.00% (0.00%–0.00%) |
| signed | Reference | 99.95% | 99.89% | 99.89% | 99.95% | 96.56% (53.75%–98.63%) | 53.38% (14.32%–77.85%) |
| signed | No second-layer bias | 99.79% | 99.79% | 99.79% | 99.79% | 99.42% (94.45%–99.95%) | 99.79% (97.94%–100.00%) |
| signed | Shared long offsets | 99.05% | 99.00% | 98.94% | 98.94% | 98.57% (77.01%–99.47%) | 97.73% (85.99%–99.58%) |

Removing the second-layer preference improved C at 12 tokens in all five seeds. Most stories still failed at least one of the four questions. At 11 tokens, the median was just 0.16%. The signed model transferred much more reliably under this intervention.

With shared long offsets, C also lost accuracy on the original training frames. These runs cannot isolate a failure to transfer because the model already struggled on the familiar format. This study tests a specific architecture, data generator and training budget.

## What changes

- **Reference** fits a separate bias for each relative distance in each head of both layers.
- **No second-layer bias** freezes every second-layer distance bias at one from initialization. Adding the same value to every allowed attention score cancels during normalization. The first layer, the causal mask and both layers' content-dependent attention remain intact.
- **Shared long offsets** adds one exploratory restriction to the previous arm. Each first-layer head uses one learned bias for all distances of four or more. Distances within the four-word clause keep independent entries. This condition uses the experimenter's knowledge of the clause length.

Every model trains from scratch on CPU with one thread, width 48, two layers, two heads, 600 AdamW updates at 0.007 and 64 examples per update. Each seed determines the initial weights, row draws and a shuffled schedule with 300 batches of each training frame. Within each architecture all conditions share those draws and the same 518,400 input tokens per run. C calibrates thresholds after each training update, using the preceding forward pass. We never fit on the evaluation rows. Each model gets the prompt only, then predicts the missing answer over all 50 words.

## How to read the scores

A story has two people and two objects. We ask about both people, reverse the clauses, and ask both questions again. The **all-four** score gives credit only when all four top predictions are correct. Individual accuracy counts each prediction separately. Each frame tests 1,892 distinct stories, or 7,568 prompts. There are only 25 held-out unordered noun pairs. Each story recurs in every condition.

| Question after the ten-word story | Total tokens | Seen in training |
|---|---:|---|
| Item kept by NAME | 14 | Yes |
| kept by NAME | 13 | Yes |
| Item by NAME | 13 | No |
| the Item by NAME | 14 | No |
| by NAME | 12 | No |
| NAME | 11 | No |

The final two prompts remove both distance and wording cues. A bare name is a retrieval probe that presupposes the task. This test does not establish general reading ability. Even without an explicit second-layer distance bias, the first layer and the causal mask can transmit order information.

## Reproduction

From the experiment directory, run the commands below. The second command fills in the optional arm and reuses existing runs only when source and checkpoint hashes match. The trainer saves separate checkpoints and per-seed results in this folder.

```sh
.venv/bin/python -B -m positive_lab.spacing
.venv/bin/python -B -m positive_lab.spacing --far
.venv/bin/python -B -m unittest positive_lab.test_spacing
```

[Study implementation](../../spacing.py) · [Tests](../../test_spacing.py) · [Two-arm results](summary.json) · [Results including shared long offsets](summary_with_far.json)
