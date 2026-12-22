# Matched social challenge · reserved · growing64

Only the final exit at stage four is scored. Each row shows one checkpoint and one task.

| Model | Seed | Task | Exact | Forced | Word count ceiling | Whole groups | Group ceiling |
|---|---:|---|---:|---:|---:|---:|---:|
| signed | 101 | statement kind | 182/768 (23.7%) | 191/768 (24.9%) | 192/768 (25.0%) | 0/192 (0.0%) | 0% |
| signed | 101 | belief location | 0/768 (0.0%) | 384/768 (50.0%) | 384/768 (50.0%) | 0/96 (0.0%) | 0% |
| signed | 202 | statement kind | 110/768 (14.3%) | 189/768 (24.6%) | 192/768 (25.0%) | 0/192 (0.0%) | 0% |
| signed | 202 | belief location | 11/768 (1.4%) | 382/768 (49.7%) | 384/768 (50.0%) | 0/96 (0.0%) | 0% |
| signed | 303 | statement kind | 188/768 (24.5%) | 187/768 (24.3%) | 192/768 (25.0%) | 0/192 (0.0%) | 0% |
| signed | 303 | belief location | 0/768 (0.0%) | 384/768 (50.0%) | 384/768 (50.0%) | 0/96 (0.0%) | 0% |
| A | 101 | statement kind | 0/768 (0.0%) | 192/768 (25.0%) | 192/768 (25.0%) | 0/192 (0.0%) | 0% |
| A | 101 | belief location | 0/768 (0.0%) | 384/768 (50.0%) | 384/768 (50.0%) | 0/96 (0.0%) | 0% |
| A | 202 | statement kind | 80/768 (10.4%) | 192/768 (25.0%) | 192/768 (25.0%) | 0/192 (0.0%) | 0% |
| A | 202 | belief location | 0/768 (0.0%) | 384/768 (50.0%) | 384/768 (50.0%) | 0/96 (0.0%) | 0% |
| A | 303 | statement kind | 144/768 (18.8%) | 192/768 (25.0%) | 192/768 (25.0%) | 0/192 (0.0%) | 0% |
| A | 303 | belief location | 0/768 (0.0%) | 384/768 (50.0%) | 384/768 (50.0%) | 0/96 (0.0%) | 0% |
| B | 101 | statement kind | 104/768 (13.5%) | 192/768 (25.0%) | 192/768 (25.0%) | 0/192 (0.0%) | 0% |
| B | 101 | belief location | 32/768 (4.2%) | 384/768 (50.0%) | 384/768 (50.0%) | 0/96 (0.0%) | 0% |
| B | 202 | statement kind | 0/768 (0.0%) | 192/768 (25.0%) | 192/768 (25.0%) | 0/192 (0.0%) | 0% |
| B | 202 | belief location | 0/768 (0.0%) | 384/768 (50.0%) | 384/768 (50.0%) | 0/96 (0.0%) | 0% |
| B | 303 | statement kind | 0/768 (0.0%) | 192/768 (25.0%) | 192/768 (25.0%) | 0/192 (0.0%) | 0% |
| B | 303 | belief location | 16/768 (2.1%) | 384/768 (50.0%) | 384/768 (50.0%) | 0/96 (0.0%) | 0% |
| C | 101 | statement kind | 192/768 (25.0%) | 192/768 (25.0%) | 192/768 (25.0%) | 0/192 (0.0%) | 0% |
| C | 101 | belief location | 0/768 (0.0%) | 384/768 (50.0%) | 384/768 (50.0%) | 0/96 (0.0%) | 0% |
| C | 202 | statement kind | 96/768 (12.5%) | 192/768 (25.0%) | 192/768 (25.0%) | 0/192 (0.0%) | 0% |
| C | 202 | belief location | 0/768 (0.0%) | 384/768 (50.0%) | 384/768 (50.0%) | 0/96 (0.0%) | 0% |
| C | 303 | statement kind | 144/768 (18.8%) | 192/768 (25.0%) | 192/768 (25.0%) | 0/192 (0.0%) | 0% |
| C | 303 | belief location | 0/768 (0.0%) | 384/768 (50.0%) | 384/768 (50.0%) | 0/96 (0.0%) | 0% |

Exact requires every greedy token through the period and EOS. Forced choice ranks the summed conditional log probability of each complete answer. Ties fail.

A whole group requires all four statement classifications or all eight location answers. A deterministic rule that sees only token counts must return the same answer throughout each group. Its ceiling is 25% or 50% on individual prompts and zero on whole groups. The ceiling applies only to that restricted class of rules.

Scene variants are related. These results measure performance on fixed templates. The supplied belief cues can be read by a rule that tracks names and clause order.

[Counts, controls and hashes](summary.json)
