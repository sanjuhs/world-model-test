# Does a hidden-state edit depend on the question?

Use the shortest ownership probes with 96 base scenes. Each has two swapped versions and two questions. At an object position copy its entire 64-value hidden state from the swapped scene and rerun the remaining blocks. Measure movement in the donor object’s logit relative to the original object. Repeat the same edit with the question about the other person. The edited vectors are identical across questions by causal masking.

Each row averages three runs when complete, with 384 paired edits per seed. A positive difference means the edit shifted predictions more when that person was queried. The layer-eight edit cannot reach the answer position and must have zero effect. Inspect sign and size by seed before drawing conclusions. This intervention changes a whole state. It cannot isolate a dedicated neuron or establish that the object was recalled correctly.

| Budget | Model | Runs | Layer | Queried | Other | Difference |
|---|---|---:|---:|---:|---:|---:|
| 10M | signed | 3 | 2 | +3.767632 | +3.765575 | +0.002057 |
| 10M | signed | 3 | 4 | +0.030052 | +0.029953 | +0.000099 |
| 10M | signed | 3 | 6 | +0.013148 | +0.012997 | +0.000150 |
| 10M | signed | 3 | 7 | +0.008124 | +0.007948 | +0.000176 |
| 10M | signed | 3 | 8 | +0.000000 | +0.000000 | +0.000000 |
| 10M | C | 3 | 2 | -0.000674 | -0.000750 | +0.000076 |
| 10M | C | 3 | 4 | +0.000319 | +0.000327 | -0.000008 |
| 10M | C | 3 | 6 | +0.000118 | +0.000126 | -0.000008 |
| 10M | C | 3 | 7 | +0.000124 | +0.000127 | -0.000004 |
| 10M | C | 3 | 8 | +0.000000 | +0.000000 | +0.000000 |
| 10M | tied_B | 3 | 2 | +0.032912 | +0.032872 | +0.000040 |
| 10M | tied_B | 3 | 4 | +0.000622 | +0.000637 | -0.000014 |
| 10M | tied_B | 3 | 6 | +0.000380 | +0.000378 | +0.000002 |
| 10M | tied_B | 3 | 7 | -0.000175 | -0.000176 | +0.000001 |
| 10M | tied_B | 3 | 8 | +0.000000 | +0.000000 | +0.000000 |
| 20M | signed | 1 | 2 | +0.048557 | +0.054661 | -0.006104 |
| 20M | signed | 1 | 4 | +0.020103 | +0.019841 | +0.000262 |
| 20M | signed | 1 | 6 | +0.002448 | +0.001815 | +0.000632 |
| 20M | signed | 1 | 7 | +0.002643 | +0.002548 | +0.000096 |
| 20M | signed | 1 | 8 | +0.000000 | +0.000000 | +0.000000 |
| 20M | C | 1 | 2 | +0.001554 | +0.001697 | -0.000142 |
| 20M | C | 1 | 4 | +0.000262 | +0.000314 | -0.000052 |
| 20M | C | 1 | 6 | -0.000320 | -0.000303 | -0.000017 |
| 20M | C | 1 | 7 | -0.000124 | -0.000115 | -0.000009 |
| 20M | C | 1 | 8 | +0.000000 | +0.000000 | +0.000000 |
| 20M | tied_B | 1 | 2 | +0.014608 | +0.014580 | +0.000028 |
| 20M | tied_B | 1 | 4 | +0.004855 | +0.004854 | +0.000002 |
| 20M | tied_B | 1 | 6 | +0.000383 | +0.000385 | -0.000002 |
| 20M | tied_B | 1 | 7 | +0.000096 | +0.000104 | -0.000008 |
| 20M | tied_B | 1 | 8 | +0.000000 | +0.000000 | +0.000000 |
| 30M | signed | 1 | 2 | +0.309232 | +0.311301 | -0.002069 |
| 30M | signed | 1 | 4 | +0.016171 | +0.017009 | -0.000838 |
| 30M | signed | 1 | 6 | +0.005630 | +0.006184 | -0.000553 |
| 30M | signed | 1 | 7 | +0.000411 | +0.000411 | -0.000001 |
| 30M | signed | 1 | 8 | +0.000000 | +0.000000 | +0.000000 |
| 30M | C | 1 | 2 | -0.000366 | -0.000639 | +0.000274 |
| 30M | C | 1 | 4 | +0.000585 | +0.000554 | +0.000031 |
| 30M | C | 1 | 6 | +0.000119 | +0.000151 | -0.000032 |
| 30M | C | 1 | 7 | +0.000223 | +0.000216 | +0.000007 |
| 30M | C | 1 | 8 | +0.000000 | +0.000000 | +0.000000 |
| 30M | tied_B | 1 | 2 | +0.014676 | +0.014750 | -0.000074 |
| 30M | tied_B | 1 | 4 | +0.004468 | +0.004470 | -0.000002 |
| 30M | tied_B | 1 | 6 | -0.000017 | -0.000011 | -0.000007 |
| 30M | tied_B | 1 | 7 | +0.000204 | +0.000210 | -0.000006 |
| 30M | tied_B | 1 | 8 | +0.000000 | +0.000000 | +0.000000 |
