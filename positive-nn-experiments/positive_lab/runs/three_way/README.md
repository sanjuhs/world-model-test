# Does the output follow the attention destination?

For tied B with mixed training on the unseen brief question, the median destination advantage was **+13.85 percentage points**. The median fraction of prompts following both destinations was 4.11%.

Every checkpoint sees 2,700 prompts per frame, including initial errors. Each of 450 shared scenes asks about three owners in both clause orders. Both edits move the highest-attended noun’s entire weight in each head to another noun while preserving total noun attention. The two destinations are the remaining nouns in text order. Only the final query in layer two changes.

Clean is initial accuracy. Source right means the chosen source equals the answer. Destination counts edits predicting the receiving noun. Rival counts edits predicting the other destination. Gap subtracts rival from destination within each seed. Both requires both edits to predict their respective destinations. Unchanged counts edits keeping the original top word.

## Five-seed medians

All rates are percentages. The gap uses percentage points. Each column is summarized independently.

| Model | Training | Query | Seed | Clean | Source right | Destination | Rival | Gap, pp | Both | Unchanged |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tied_B | uniform | brief | All | 46.04 | 33.96 | 35.98 | 17.61 | 16.70 | 8.41 | 81.81 |
| tied_B | uniform | full | All | 78.44 | 56.41 | 45.93 | 14.74 | 34.26 | 14.26 | 59.20 |
| tied_B | mixed | brief | All | 33.15 | 33.37 | 32.04 | 19.22 | 13.85 | 4.11 | 85.83 |
| tied_B | mixed | full | All | 33.56 | 33.33 | 64.63 | 34.94 | 29.69 | 29.44 | 40.65 |
| tied_signed | uniform | brief | All | 79.37 | 97.00 | 85.72 | 1.52 | 84.37 | 80.93 | 10.67 |
| tied_signed | uniform | full | All | 99.85 | 99.67 | 99.02 | 0.22 | 98.80 | 98.44 | 0.94 |
| tied_signed | mixed | brief | All | 91.81 | 95.56 | 95.00 | 0.74 | 94.26 | 92.93 | 3.74 |
| tied_signed | mixed | full | All | 99.96 | 100.00 | 99.98 | 0.00 | 99.98 | 99.96 | 0.04 |

## Size of the intervention

Mass moved sums the two heads, with maximum 2. The two rightmost columns show mean Euclidean change in the mixed value vector before output projection, summarized by the median seed.

| Model | Training | Query | Noun mass | Mass moved | Change A | Change B |
|---|---|---|---:|---:|---:|---:|
| tied_B | uniform | brief | 0.3714 | 0.3213 | 0.862 | 0.941 |
| tied_B | uniform | full | 0.7231 | 0.5497 | 2.210 | 2.103 |
| tied_B | mixed | brief | 0.4646 | 0.4487 | 1.232 | 1.075 |
| tied_B | mixed | full | 1.6960 | 1.1982 | 3.875 | 2.934 |
| tied_signed | uniform | brief | 1.2116 | 1.1489 | 5.320 | 5.267 |
| tied_signed | uniform | full | 1.5476 | 1.5095 | 6.969 | 6.924 |
| tied_signed | mixed | brief | 1.2463 | 1.1874 | 5.584 | 5.545 |
| tied_signed | mixed | full | 1.7138 | 1.6781 | 7.621 | 7.611 |

Maximum per-head matching or noun-mass error was 4.21e-08. Maximum clean replay error was 1.3e-05 logits. Unmodified replay changed 0 top predictions. Original clean counts matched the training reports. Equal attention movement can change values unequally. The intervention uses known noun positions and leaves open how the original selection arose.

## Every seed

| Model | Training | Query | Seed | Clean | Source right | Destination | Rival | Gap, pp | Both | Unchanged |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tied_B | uniform | brief | 257 | 50.15 | 36.26 | 43.48 | 27.04 | 16.44 | 11.41 | 82.28 |
| tied_B | uniform | full | 257 | 90.48 | 65.19 | 53.24 | 10.69 | 42.56 | 38.85 | 59.20 |
| tied_B | uniform | brief | 269 | 56.44 | 45.56 | 35.07 | 17.61 | 17.46 | 15.52 | 81.13 |
| tied_B | uniform | full | 269 | 80.15 | 56.41 | 57.96 | 14.74 | 43.22 | 39.15 | 53.37 |
| tied_B | uniform | brief | 281 | 37.70 | 33.59 | 15.15 | 11.85 | 3.30 | 0.67 | 95.70 |
| tied_B | uniform | full | 281 | 78.44 | 52.59 | 45.02 | 22.83 | 22.19 | 12.15 | 66.69 |
| tied_B | uniform | brief | 293 | 46.04 | 33.96 | 35.98 | 19.28 | 16.70 | 7.78 | 81.81 |
| tied_B | uniform | full | 293 | 62.07 | 34.78 | 36.70 | 24.93 | 11.78 | 5.22 | 81.93 |
| tied_B | uniform | brief | 307 | 37.52 | 33.33 | 42.81 | 11.39 | 31.43 | 8.41 | 70.19 |
| tied_B | uniform | full | 307 | 64.19 | 57.56 | 45.93 | 11.67 | 34.26 | 14.26 | 58.11 |
| tied_B | mixed | brief | 257 | 33.44 | 33.37 | 32.04 | 18.19 | 13.85 | 3.37 | 85.83 |
| tied_B | mixed | full | 257 | 33.56 | 33.33 | 65.07 | 34.78 | 30.30 | 30.26 | 40.17 |
| tied_B | mixed | brief | 269 | 32.85 | 33.33 | 30.72 | 16.93 | 13.80 | 3.26 | 84.35 |
| tied_B | mixed | full | 269 | 33.78 | 33.33 | 64.63 | 34.94 | 29.69 | 29.44 | 47.69 |
| tied_B | mixed | brief | 281 | 33.15 | 33.33 | 31.70 | 19.22 | 12.48 | 8.04 | 88.46 |
| tied_B | mixed | full | 281 | 33.11 | 33.33 | 65.93 | 33.78 | 32.15 | 31.89 | 40.65 |
| tied_B | mixed | brief | 293 | 32.96 | 33.37 | 35.41 | 19.24 | 16.17 | 11.89 | 86.59 |
| tied_B | mixed | full | 293 | 32.74 | 33.33 | 62.00 | 37.31 | 24.69 | 24.48 | 48.87 |
| tied_B | mixed | brief | 307 | 33.44 | 33.41 | 34.37 | 19.69 | 14.69 | 4.11 | 84.89 |
| tied_B | mixed | full | 307 | 33.74 | 33.33 | 63.74 | 36.07 | 27.67 | 27.56 | 40.41 |
| tied_signed | uniform | brief | 257 | 79.37 | 91.78 | 85.72 | 1.35 | 84.37 | 80.93 | 10.67 |
| tied_signed | uniform | full | 257 | 97.15 | 99.67 | 99.02 | 0.22 | 98.80 | 98.44 | 0.94 |
| tied_signed | uniform | brief | 269 | 93.78 | 98.07 | 96.96 | 0.63 | 96.33 | 95.00 | 2.72 |
| tied_signed | uniform | full | 269 | 100.00 | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 |
| tied_signed | uniform | brief | 281 | 94.33 | 97.00 | 93.33 | 1.52 | 91.81 | 90.89 | 7.17 |
| tied_signed | uniform | full | 281 | 99.85 | 97.41 | 98.20 | 1.22 | 96.98 | 96.96 | 3.04 |
| tied_signed | uniform | brief | 293 | 73.41 | 57.00 | 81.65 | 11.57 | 70.07 | 69.44 | 29.59 |
| tied_signed | uniform | full | 293 | 99.44 | 66.52 | 83.28 | 16.70 | 66.57 | 66.56 | 33.48 |
| tied_signed | uniform | brief | 307 | 79.30 | 97.74 | 81.00 | 1.57 | 79.43 | 76.93 | 16.65 |
| tied_signed | uniform | full | 307 | 100.00 | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 |
| tied_signed | mixed | brief | 257 | 91.81 | 95.78 | 95.00 | 0.74 | 94.26 | 92.93 | 3.74 |
| tied_signed | mixed | full | 257 | 100.00 | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 |
| tied_signed | mixed | brief | 269 | 83.78 | 92.33 | 90.78 | 1.65 | 89.13 | 87.48 | 8.57 |
| tied_signed | mixed | full | 269 | 99.93 | 100.00 | 99.98 | 0.00 | 99.98 | 99.96 | 0.04 |
| tied_signed | mixed | brief | 281 | 84.26 | 94.30 | 89.24 | 1.59 | 87.65 | 85.44 | 8.83 |
| tied_signed | mixed | full | 281 | 99.96 | 99.96 | 99.94 | 0.00 | 99.94 | 99.93 | 0.04 |
| tied_signed | mixed | brief | 293 | 97.70 | 99.52 | 98.20 | 0.48 | 97.72 | 97.11 | 1.31 |
| tied_signed | mixed | full | 293 | 100.00 | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 |
| tied_signed | mixed | brief | 307 | 92.19 | 95.56 | 96.59 | 0.50 | 96.09 | 95.07 | 2.28 |
| tied_signed | mixed | full | 307 | 99.93 | 99.96 | 99.96 | 0.00 | 99.96 | 99.96 | 0.04 |

## Raw predictions

Each compressed JSON Lines file contains both frames with all predictions, positions and movement sizes. The summary includes clean successes and failures separately, six-answer scene counts and byte hashes.

[Prospective plan](../../THREE_WAY.md) · [Code](../../three_way.py) · [Summary](results.json)

- [tied_B_uniform_257.jsonl.gz](tied_B_uniform_257.jsonl.gz)
- [tied_B_uniform_269.jsonl.gz](tied_B_uniform_269.jsonl.gz)
- [tied_B_uniform_281.jsonl.gz](tied_B_uniform_281.jsonl.gz)
- [tied_B_uniform_293.jsonl.gz](tied_B_uniform_293.jsonl.gz)
- [tied_B_uniform_307.jsonl.gz](tied_B_uniform_307.jsonl.gz)
- [tied_B_mixed_257.jsonl.gz](tied_B_mixed_257.jsonl.gz)
- [tied_B_mixed_269.jsonl.gz](tied_B_mixed_269.jsonl.gz)
- [tied_B_mixed_281.jsonl.gz](tied_B_mixed_281.jsonl.gz)
- [tied_B_mixed_293.jsonl.gz](tied_B_mixed_293.jsonl.gz)
- [tied_B_mixed_307.jsonl.gz](tied_B_mixed_307.jsonl.gz)
- [tied_signed_uniform_257.jsonl.gz](tied_signed_uniform_257.jsonl.gz)
- [tied_signed_uniform_269.jsonl.gz](tied_signed_uniform_269.jsonl.gz)
- [tied_signed_uniform_281.jsonl.gz](tied_signed_uniform_281.jsonl.gz)
- [tied_signed_uniform_293.jsonl.gz](tied_signed_uniform_293.jsonl.gz)
- [tied_signed_uniform_307.jsonl.gz](tied_signed_uniform_307.jsonl.gz)
- [tied_signed_mixed_257.jsonl.gz](tied_signed_mixed_257.jsonl.gz)
- [tied_signed_mixed_269.jsonl.gz](tied_signed_mixed_269.jsonl.gz)
- [tied_signed_mixed_281.jsonl.gz](tied_signed_mixed_281.jsonl.gz)
- [tied_signed_mixed_293.jsonl.gz](tied_signed_mixed_293.jsonl.gz)
- [tied_signed_mixed_307.jsonl.gz](tied_signed_mixed_307.jsonl.gz)
