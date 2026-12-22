# Is the question-length failure in the first or second layer?

This exploratory intervention keeps “by NAME” and every story word fixed. At the final query only, increase the distances to the story by two in layer 1, layer 2, or both. The distance to “by” stays fixed. This places the query at the distance of “Item kept by NAME” without adding the missing tokens. The shorter control subtracts one and the intermediate control adds one in both layers. No answer, donor prompt or parameter update is used.

All 30 [multi-owner models](../transfer/README.md) are frozen. Each cell is the median percentage of 400 scenes answered completely across the five seeds. Every named person must be answered correctly in both clause orders. A successful run meets the original 90% criterion on three-person scenes. This analysis followed inspection of the failures. It reuses the same stories and cannot serve as an independent benchmark.

## 3 people

| Model | Layer 2 bias | Original | Shift 1st | Shift 2nd | Shift both | Both −1 | Both +1 | ≥90% after both +2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tied_B | learned | 0.00% | 0.00% | 97.25% | 100.00% | 0.00% | 100.00% | 4/5 |
| tied_B | constant | 31.75% | 29.25% | 31.75% | 29.25% | 2.25% | 100.00% | 2/5 |
| C | learned | 0.00% | 0.00% | 99.50% | 100.00% | 0.00% | 100.00% | 5/5 |
| C | constant | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 1/5 |
| tied_signed | learned | 0.00% | 0.25% | 79.00% | 100.00% | 0.00% | 100.00% | 5/5 |
| tied_signed | constant | 90.00% | 100.00% | 90.00% | 100.00% | 81.75% | 100.00% | 5/5 |

## 4 people

| Model | Layer 2 bias | Original | Shift 1st | Shift 2nd | Shift both | Both −1 | Both +1 | ≥90% after both +2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tied_B | learned | 0.00% | 0.00% | 83.25% | 99.00% | 0.00% | 0.25% | 3/5 |
| tied_B | constant | 20.00% | 21.50% | 20.00% | 21.50% | 0.00% | 71.50% | 1/5 |
| C | learned | 0.00% | 0.00% | 78.25% | 98.25% | 0.00% | 0.50% | 5/5 |
| C | constant | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 1/5 |
| tied_signed | learned | 0.00% | 0.00% | 58.00% | 87.25% | 0.00% | 2.00% | 2/5 |
| tied_signed | constant | 85.50% | 97.25% | 85.50% | 97.25% | 74.50% | 99.75% | 5/5 |

With constant layer 2 bias, changing layer 2 distances cannot affect predictions. We checked this null intervention separately for each checkpoint and reproduced all unmodified scores. This control uses the known boundary between evidence and query. A model could still use position within fact clauses to join a person and an item.

[Per-seed scores, counts and hashes](summary.json) · [Probe code](../../offset_probe.py)
