# Retrieval when sentences change length

The test asks about every person in the same scene and in reverse clause order. A three-owner scene requires six correct answers. Each column uses 450 scenes per model, shared across all seeds. Only mixed-length test scenes are scored. Results come from new models trained to output a single word.

## Primary comparison for tied B

Each row compares two runs initialized identically. Both use the shortest unseen query, “item handled by NAME”. Changing the training layout also changes the variety of verbs within a story.

| Seed | Same form in each story | Mixed forms | Change in percentage points |
|---|---:|---:|---:|
| 257 | 0/450 | 0/450 | +0.00 |
| 269 | 4/450 | 0/450 | -0.89 |
| 281 | 0/450 | 0/450 | +0.00 |
| 293 | 0/450 | 0/450 | +0.00 |
| 307 | 0/450 | 0/450 | +0.00 |

The median paired change was **+0.00 percentage points**. 0 of five seeds improved. The mixed curriculum reached 90% complete scenes in 0 of five runs.

## All models

Median percentage of scenes solved over five seeds. “Full” uses a familiar question, “new” changes the wording at the same length and “brief” shortens the question by one word below the training minimum. Four owners exceeds the training range. Constant B is tied B with a fixed second-layer distance table.

| Model | Training | Two full | Three full | Three new | Three brief | Four full | Four brief | Strong on three brief |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tied_B | uniform | 98.44% | 17.56% | 17.56% | 0.00% | 0.00% | 0.00% | 0/5 |
| tied_B | mixed | 1.56% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0/5 |
| tied_signed | uniform | 100.00% | 99.11% | 98.89% | 29.33% | 16.44% | 12.89% | 0/5 |
| tied_signed | mixed | 100.00% | 99.78% | 99.78% | 60.00% | 14.67% | 12.44% | 0/5 |
| B | uniform | 1.56% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0/5 |
| B | mixed | 2.44% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0/5 |
| C | uniform | 98.44% | 2.22% | 2.22% | 0.00% | 0.00% | 0.00% | 0/5 |
| C | mixed | 1.33% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0/5 |
| A | uniform | 3.11% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0/5 |
| A | mixed | 2.89% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0/5 |
| signed | uniform | 100.00% | 99.33% | 99.33% | 99.56% | 97.11% | 98.22% | 3/5 |
| signed | mixed | 100.00% | 100.00% | 100.00% | 99.56% | 84.89% | 84.44% | 3/5 |
| constant_B | uniform | 1.33% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 1/5 |
| constant_B | mixed | 1.11% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 1/5 |

## How to read this test

Every name and noun is familiar. Training never puts a reserved noun pair together. A lookup strategy that identifies a matching name and finds the next noun could solve this task. These results do not measure free-form answers or language modeling. Full records include prompt accuracy counts, both additional familiar frames, silent units and low-variation units at each layer.

[Pre-run plan](../../VARIED.md) · [Data checks](../../VARIED_DATA.md) · [Code](../../varied_run.py) · [All counts and hashes](summary.json)
