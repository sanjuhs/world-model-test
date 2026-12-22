# Can the model retrieve items for more people?

Each entry gives the median percentage of scenes solved completely across five fresh seeds. Every person must be answered correctly in both clause orders. Each frame reuses the same 400 scenes for that owner count. The second layer has either learned or constant distance preferences. Both layers retain content-based attention.

| Model | Distance | Two, full | Three, full | Three, new wording | Three, by | Three, name | Four, full | Four, by | Strong on three, by |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tied_B | learned | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 99.25% | 0.00% | 0/5 |
| tied_B | constant | 100.00% | 100.00% | 100.00% | 31.75% | 2.75% | 100.00% | 20.00% | 1/5 |
| C | learned | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 98.25% | 0.00% | 0/5 |
| C | constant | 1.25% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 1/5 |
| tied_signed | learned | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 87.00% | 0.00% | 0/5 |
| tied_signed | constant | 100.00% | 100.00% | 100.00% | 90.00% | 81.75% | 97.25% | 85.50% | 3/5 |

Full means “Item kept by NAME”. New wording uses “kept by NAME” at a familiar length. “by NAME” and bare names are shorter than all training queries. The last column counts runs scoring at least 90% on the main unseen three-person condition. The four-person conditions have one more owner than any training story. The fact clauses use the same format throughout. New spacing and new syntax can fail independently.

[Pre-run plan](../../TRANSFER.md) · [All scores by seed](summary.json) · [Training and evaluation code](../../transfer.py)
