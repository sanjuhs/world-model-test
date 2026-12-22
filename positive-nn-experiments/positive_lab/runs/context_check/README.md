# Do the growing models use earlier context?

Run from the repository root with one CPU thread. Repeating this command adds new
growing64 checkpoints and reuses results whose model and probe hashes match.

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B -m positive_lab.context_check

All checkpoints see the same validation data from all four lessons, including future
lessons for earlier models. We retained 189,920 of 256,834 scored targets
(73.9%) in 36,166 matched groups. We excluded window position
zero, padding, unscored overlap and singleton groups. Within each source, lesson,
mode, position and last input token, we shuffled occurrences with seed 84137 and
moved each label one place around the cycle. No occurrence maps to itself.
57.6% of replacement labels happened to agree and
11.6% of matched prefixes were identical. Both remain in the averages.

Gain is permuted minus actual mean negative log probability in nats per matched token.
Positive values indicate that the actual earlier prefix helps predict the label.
The add-one bigram control fitted on stage 1 training tokens scored 5.305363
in both conditions, with exactly 0.0 gain and equal sorted per-token loss arrays.

High counts correct top predictions at least one nat above the runner-up.
Lost counts how often the assigned prefix changes such a prediction away from the
original label. We use the inverse permutation to follow each label to its new prefix.

| Stage | Depth | Model | Seed | Actual | Permuted | Gain | Prose gain | QA gain | High | Lost | Lost / high |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | A | 101 | 5.4057 | 5.4490 | 0.0433 | 0.0420 | 0.0454 | 44,452 | 1,157 | 2.6% |
| 1 | 2 | A | 202 | 5.4564 | 5.5002 | 0.0438 | 0.0363 | 0.0497 | 43,029 | 1,282 | 3.0% |
| 1 | 2 | A | 303 | 5.4715 | 5.5168 | 0.0454 | 0.0466 | 0.0468 | 43,611 | 1,210 | 2.8% |
| 1 | 2 | B | 101 | 5.4280 | 5.4650 | 0.0369 | 0.0389 | 0.0376 | 42,448 | 1,055 | 2.5% |
| 1 | 2 | B | 202 | 5.3920 | 5.4313 | 0.0393 | 0.0490 | 0.0362 | 41,783 | 1,064 | 2.5% |
| 1 | 2 | B | 303 | 5.4621 | 5.4947 | 0.0326 | 0.0341 | 0.0334 | 42,868 | 993 | 2.3% |
| 1 | 2 | C | 101 | 5.4702 | 5.5005 | 0.0303 | 0.0210 | 0.0360 | 41,386 | 1,132 | 2.7% |
| 1 | 2 | C | 202 | 5.4902 | 5.5295 | 0.0393 | 0.0546 | 0.0333 | 41,505 | 1,431 | 3.4% |
| 1 | 2 | C | 303 | 5.5432 | 5.5677 | 0.0245 | 0.0181 | 0.0287 | 41,566 | 1,162 | 2.8% |
| 1 | 2 | signed | 101 | 5.3996 | 5.6006 | 0.2010 | 0.3657 | 0.1235 | 47,491 | 4,074 | 8.6% |
| 1 | 2 | signed | 202 | 5.3293 | 5.5334 | 0.2041 | 0.3445 | 0.1404 | 47,288 | 4,338 | 9.2% |
| 1 | 2 | signed | 303 | 5.3075 | 5.5093 | 0.2018 | 0.3739 | 0.1212 | 48,428 | 4,130 | 8.5% |
| 2 | 4 | A | 101 | 5.1728 | 5.3030 | 0.1303 | 0.1813 | 0.1091 | 52,359 | 3,699 | 7.1% |
| 2 | 4 | A | 202 | 5.2561 | 5.3850 | 0.1289 | 0.1704 | 0.1139 | 51,846 | 3,407 | 6.6% |
| 2 | 4 | A | 303 | 5.2228 | 5.3690 | 0.1461 | 0.2169 | 0.1176 | 54,555 | 3,659 | 6.7% |
| 2 | 4 | B | 101 | 5.1115 | 5.2144 | 0.1029 | 0.1438 | 0.0866 | 49,765 | 3,045 | 6.1% |
| 2 | 4 | B | 202 | 5.0977 | 5.2008 | 0.1031 | 0.1513 | 0.0834 | 50,815 | 2,898 | 5.7% |
| 2 | 4 | B | 303 | 5.1748 | 5.2898 | 0.1150 | 0.1707 | 0.0903 | 50,114 | 3,219 | 6.4% |
| 2 | 4 | C | 101 | 5.0559 | 5.1886 | 0.1327 | 0.1977 | 0.1063 | 52,579 | 3,626 | 6.9% |
| 2 | 4 | C | 202 | 5.0229 | 5.1451 | 0.1222 | 0.1870 | 0.0951 | 52,502 | 3,494 | 6.7% |
| 2 | 4 | C | 303 | 5.0099 | 5.1544 | 0.1445 | 0.2408 | 0.1015 | 52,232 | 3,999 | 7.7% |
| 2 | 4 | signed | 101 | 4.7810 | 5.2949 | 0.5139 | 0.8642 | 0.3501 | 61,235 | 8,780 | 14.3% |
| 2 | 4 | signed | 202 | 4.8286 | 5.3352 | 0.5066 | 0.8652 | 0.3389 | 59,488 | 8,570 | 14.4% |
| 2 | 4 | signed | 303 | 4.7733 | 5.2586 | 0.4853 | 0.8123 | 0.3353 | 61,164 | 7,851 | 12.8% |
| 3 | 6 | A | 101 | 5.0253 | 5.2602 | 0.2350 | 0.3497 | 0.1827 | 58,434 | 5,211 | 8.9% |
| 3 | 6 | A | 202 | 5.0532 | 5.2833 | 0.2301 | 0.3253 | 0.1879 | 58,536 | 5,018 | 8.6% |
| 3 | 6 | A | 303 | 5.0627 | 5.3090 | 0.2463 | 0.3644 | 0.1932 | 60,639 | 5,495 | 9.1% |
| 3 | 6 | B | 101 | 5.0192 | 5.2163 | 0.1972 | 0.2954 | 0.1542 | 55,685 | 4,887 | 8.8% |
| 3 | 6 | B | 202 | 5.1732 | 5.3660 | 0.1928 | 0.2621 | 0.1631 | 55,113 | 5,036 | 9.1% |
| 3 | 6 | B | 303 | 5.2634 | 5.4716 | 0.2083 | 0.3025 | 0.1650 | 53,657 | 4,994 | 9.3% |
| 3 | 6 | C | 101 | 4.7198 | 4.9564 | 0.2366 | 0.3608 | 0.1811 | 58,961 | 5,126 | 8.7% |
| 3 | 6 | C | 202 | 4.7573 | 4.9977 | 0.2405 | 0.3648 | 0.1838 | 58,804 | 5,665 | 9.6% |
| 3 | 6 | C | 303 | 4.6397 | 4.8887 | 0.2490 | 0.4071 | 0.1760 | 58,683 | 5,378 | 9.2% |
| 3 | 6 | signed | 101 | 4.3241 | 5.0939 | 0.7698 | 1.3274 | 0.4993 | 69,257 | 11,997 | 17.3% |
| 3 | 6 | signed | 202 | 4.4211 | 5.1823 | 0.7612 | 1.3088 | 0.4979 | 67,731 | 12,192 | 18.0% |
| 3 | 6 | signed | 303 | 4.3284 | 5.1094 | 0.7810 | 1.3093 | 0.5272 | 69,641 | 12,138 | 17.4% |
| 4 | 8 | A | 101 | 4.7945 | 5.0616 | 0.2671 | 0.3987 | 0.1900 | 56,921 | 5,636 | 9.9% |
| 4 | 8 | A | 202 | 4.7584 | 5.0272 | 0.2688 | 0.4033 | 0.1956 | 56,918 | 5,118 | 9.0% |
| 4 | 8 | A | 303 | 4.8332 | 5.1372 | 0.3040 | 0.4615 | 0.2175 | 61,603 | 6,237 | 10.1% |
| 4 | 8 | B | 101 | 4.9193 | 5.1646 | 0.2453 | 0.3470 | 0.1915 | 56,867 | 5,350 | 9.4% |
| 4 | 8 | B | 202 | 5.0578 | 5.3093 | 0.2515 | 0.3394 | 0.2010 | 58,997 | 5,569 | 9.4% |
| 4 | 8 | B | 303 | 5.1679 | 5.4280 | 0.2601 | 0.3548 | 0.2058 | 55,728 | 5,949 | 10.7% |
| 4 | 8 | C | 101 | 4.5736 | 4.8416 | 0.2680 | 0.3823 | 0.2051 | 59,189 | 5,833 | 9.9% |
| 4 | 8 | C | 202 | 4.5043 | 4.7799 | 0.2756 | 0.4187 | 0.1961 | 56,959 | 5,866 | 10.3% |
| 4 | 8 | C | 303 | 4.4587 | 4.7111 | 0.2524 | 0.3997 | 0.1753 | 57,392 | 5,100 | 8.9% |
| 4 | 8 | signed | 101 | 4.1303 | 5.0699 | 0.9396 | 1.6230 | 0.5814 | 74,203 | 13,844 | 18.7% |
| 4 | 8 | signed | 202 | 4.1437 | 5.0888 | 0.9450 | 1.6560 | 0.5720 | 74,682 | 14,482 | 19.4% |
| 4 | 8 | signed | 303 | 4.1230 | 5.0956 | 0.9726 | 1.7037 | 0.5900 | 74,474 | 14,648 | 19.7% |

Each token receives equal weight. Repeating phrases and common tokens are more
likely to match. QA includes prompts and answers. See the JSON files for separate
lesson and mode estimates, including writing. Short multi-token spelling patterns,
punctuation and templates can all explain context sensitivity. The probe cannot
establish reasoning, long-range retrieval, or a benefit from growing the model.
The lost fraction conditions on the original model's confident successes and can
change with calibration. This is one fixed permutation of validation data, with
correlated tokens and no independent test evaluation.
