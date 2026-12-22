# Matched social challenge · dev · tied64

Only the final exit at stage four is scored. Each row shows one checkpoint and one task.

| Model | Seed | Task | Exact | Forced | Word count ceiling | Whole groups | Group ceiling |
|---|---:|---|---:|---:|---:|---:|---:|
| tied_B | 101 | statement kind | 33/384 (8.6%) | 96/384 (25.0%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| tied_B | 101 | belief location | 24/384 (6.2%) | 192/384 (50.0%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |
| tied_B | 202 | statement kind | 96/384 (25.0%) | 97/384 (25.3%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| tied_B | 202 | belief location | 0/384 (0.0%) | 192/384 (50.0%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |
| tied_B | 303 | statement kind | 23/384 (6.0%) | 96/384 (25.0%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| tied_B | 303 | belief location | 20/384 (5.2%) | 192/384 (50.0%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |
| tied_signed | 101 | statement kind | 66/384 (17.2%) | 96/384 (25.0%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| tied_signed | 101 | belief location | 0/384 (0.0%) | 191/384 (49.7%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |
| tied_signed | 202 | statement kind | 77/384 (20.1%) | 100/384 (26.0%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| tied_signed | 202 | belief location | 0/384 (0.0%) | 190/384 (49.5%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |
| tied_signed | 303 | statement kind | 31/384 (8.1%) | 94/384 (24.5%) | 96/384 (25.0%) | 0/96 (0.0%) | 0% |
| tied_signed | 303 | belief location | 0/384 (0.0%) | 191/384 (49.7%) | 192/384 (50.0%) | 0/48 (0.0%) | 0% |

Exact requires every greedy token through the period and EOS. Forced choice ranks the summed conditional log probability of each complete answer. Ties fail.

A whole group requires all four statement classifications or all eight location answers. A deterministic rule that sees only token counts must return the same answer throughout each group. Its ceiling is 25% or 50% on individual prompts and zero on whole groups. The ceiling applies only to that restricted class of rules.

Scene variants are related. These results measure performance on fixed templates. The supplied belief cues can be read by a rule that tracks names and clause order.

[Counts, controls and hashes](summary.json)
