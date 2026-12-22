# Matched social challenge · dev · growing64

Only the final exit at stage four is scored. Each row shows one checkpoint and one task.

| Model | Seed | Task | Exact | Forced | Word count ceiling | Whole groups | Group ceiling |
|---|---:|---|---:|---:|---:|---:|---:|
| signed | 101 | statement kind | 94/384 (24.5%) | 94/384 (24.5%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| signed | 101 | belief location | 0/384 (0.0%) | 192/384 (50.0%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |
| signed | 202 | statement kind | 62/384 (16.1%) | 99/384 (25.8%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| signed | 202 | belief location | 11/384 (2.9%) | 192/384 (50.0%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |
| signed | 303 | statement kind | 90/384 (23.4%) | 98/384 (25.5%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| signed | 303 | belief location | 0/384 (0.0%) | 192/384 (50.0%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |
| A | 101 | statement kind | 0/384 (0.0%) | 96/384 (25.0%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| A | 101 | belief location | 0/384 (0.0%) | 193/384 (50.3%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |
| A | 202 | statement kind | 40/384 (10.4%) | 96/384 (25.0%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| A | 202 | belief location | 0/384 (0.0%) | 192/384 (50.0%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |
| A | 303 | statement kind | 72/384 (18.8%) | 96/384 (25.0%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| A | 303 | belief location | 0/384 (0.0%) | 192/384 (50.0%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |
| B | 101 | statement kind | 50/384 (13.0%) | 96/384 (25.0%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| B | 101 | belief location | 24/384 (6.2%) | 192/384 (50.0%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |
| B | 202 | statement kind | 0/384 (0.0%) | 96/384 (25.0%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| B | 202 | belief location | 0/384 (0.0%) | 192/384 (50.0%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |
| B | 303 | statement kind | 0/384 (0.0%) | 96/384 (25.0%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| B | 303 | belief location | 16/384 (4.2%) | 192/384 (50.0%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |
| C | 101 | statement kind | 96/384 (25.0%) | 96/384 (25.0%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| C | 101 | belief location | 0/384 (0.0%) | 191/384 (49.7%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |
| C | 202 | statement kind | 48/384 (12.5%) | 96/384 (25.0%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| C | 202 | belief location | 0/384 (0.0%) | 192/384 (50.0%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |
| C | 303 | statement kind | 72/384 (18.8%) | 96/384 (25.0%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| C | 303 | belief location | 0/384 (0.0%) | 193/384 (50.3%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |

Exact requires every greedy token through the period and EOS. Forced choice ranks the summed conditional log probability of each complete answer. Ties fail.

A whole group requires all four statement classifications or all eight location answers. A deterministic rule that sees only token counts must return the same answer throughout each group. Its ceiling is 25% or 50% on individual prompts and zero on whole groups. The ceiling applies only to that restricted class of rules.

Scene variants are related. These results measure performance on fixed templates. The supplied belief cues can be read by a rule that tracks names and clause order.

[Counts, controls and hashes](summary.json)
