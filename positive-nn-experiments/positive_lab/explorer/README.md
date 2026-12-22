# Inside the trained models

## [Inspect the eight-layer language model](../../LAYER_EXPLORER.html)

Open this 25 MB page in a browser. It contains all 788,481 learned parameters for each of six saved versions of model B. Three seeds allow you to compare original pretraining with a separate [supervised grammar lesson](../NUMBER_LESSONS.md). The whole computation runs locally. All 3,328 sentence prefixes come from the [two grammar grids](../NUMBER_TRANSFER_DATA.md).

1. Start with **The bird by the trees** and seed 101. The pretrained model prefers “is” at layers one through six and “are” in the final two layers. The highest-scoring final token across the full vocabulary is “in”. The two verbs together have only about 0.092% probability.
2. Click **Silence** on the initial selection. Layer one, unit 100, has the largest activation at “bird” in that layer. Removing its activation changes the final score difference from about −0.7114 to −0.7115 nats. The verb choice stays the same. A strong activation alone tells us little about the size of its effect.
3. Switch to **After lesson**. The final output now favors “is”. Try the plural and compare all four variants in the table below. Then try **cat** and **beside the boats** across the three seeds. Both nouns were absent from the lesson. The [complete test](../runs/lesson_eval/README.md) counts every group, including failures.
4. Pick any token, layer and unit. Changing a prompt or checkpoint clears the edit and keeps that coordinate selected. Selecting a new layer chooses its most active unit. **Use selected unit** in the parameter inspector looks up that unit’s largest outgoing weight. Every tensor is available, including embeddings, both attention heads, the vocabulary projection and the learned temperature.

The display has six input positions including the start token. Each position has 128 feedforward activations per layer, grouped in sets of eight. The edit multiplies one activation after competition, then the model recomputes the remaining operations. The edit has no effect on a different token at the last layer. Across seeds an index can refer to a different learned feature. Interpret changes as effects on a specific prompt and output.

### Numerical checks

All **19,968** unedited verb choices in the browser implementation matched the archived PyTorch results. Five of 39,936 verb ranks across the full vocabulary differed. The maximum absolute difference in either verb’s raw score was 0.000035 or less. Rounding can change very close ranks. These comparisons verify computation on the same examples.

The [parity checks](layer_parity.json) also compare six clean forward passes and eight edited passes with PyTorch. These cover every layer, each input position, silence and doubling. Maximum absolute differences were below 0.000003 for activations, attention and hidden states, and below 0.000014 for exit scores. Reference scores and traces stay out of the page.

Run these commands from `positive-nn-experiments` with the archived files. The builder caches checks by engine, weights, inputs, test data and verification source hashes. The browser test uses the Playwright setup described below.

```sh
.venv/bin/python -B -m unittest positive_lab.explorer.test_layer_export positive_lab.explorer.test_layer_reference
node positive_lab/explorer/test_layer_engine.cjs
.venv/bin/python -B -m positive_lab.explorer.layer_build
.venv/bin/python -B -m positive_lab.explorer.layer_build --verify
node positive_lab/explorer/layer_browser_test.cjs
```

## Inspect the 9,052-parameter word memories

Both pages run offline using the same ten trained models. Each pair starts from identical dense weights. During training one model projects each update onto the nonnegative orthant and the other permits signed values. This is the [initialization study](../runs/init_control/README.md), separate from both the two-layer decoder and the growing language models.

## [Redirect a name before lookup](../../NAME_EXPLORER.html)

1. Both stories ask about Hugo. His item stays the same. Nina’s item changes from a banana to a bell. The first pair is the first generated example.
2. Choose **No edit**. Both answers are apple. Now try **Boost 8 values × 2**. The model adds a direction derived from Nina’s learned key to the query. It receives no instruction about which object to choose. Watch the attention on each item change.
3. Try **Rotate the boost**, compare with **Signed**, then return to the original boost and choose **Find a miss**. Inspect all 48 values to see the actual edit and the effect of normalization.

An intervention succeeds only if the model first answers both questions correctly and then follows the other person in both stories. This makes the edited answer wrong for Hugo. A high rate shows that we can control a known lookup. The [full experiment](../runs/owner_steering/README.md) also includes ten models with sparse initial weights.

## [Remove information after lookup](../../WORD_EXPLORER.html)

1. Select **None** and swap the first two names. Ask about a different person. The expected answer is computed separately from the model.
2. Select **8** and **For this noun**. With the default example, removing eight of 48 retrieved values changes all five nonnegative answers for cherry. Try **Matched control** and then switch nouns. Cherry was chosen to illustrate the effect. Only nine of 25 nouns met the study criterion in at least four of five runs.
3. Expand the details to see where the model read, which values were removed and the learned weights for any word. A coordinate can contribute to several nouns. The control matches average activation across prompts and can remove much less signal for the target word. The study tests fragility of a word code. It leaves conceptual understanding open.

## Rebuild and verify

Run from `positive-nn-experiments` with the local checkpoints, Node.js and the Python environment. The browser tests additionally need Playwright Core with Chromium. Set `PLAYWRIGHT_CORE` to its installation directory if necessary.

The name page reproduces [90,000 saved prediction IDs](steer_parity.json) across ten models, nine conditions, 500 pairs and two stories per pair. The build checks the archived IDs against the browser computation. Only the aggregate counts, weights, vocabulary and story information go into the page. The word page compares [7,500 predictions](parity.json) against PyTorch. These are implementation checks on existing examples.

**Provenance limit.** Two source files named `owner_steering.py` shared a key in the original study manifest. The saved hash covers the [pair generator](../../curriculum/owner_steering.py). The [exporter](steer_export.py) pins the [scorer](../owner_steering.py) and results separately as of export time. This cannot recover a missing run-time source hash.

```sh
.venv/bin/python -B -m unittest positive_lab.explorer.test_export positive_lab.explorer.test_steer_export
.venv/bin/python -B -m positive_lab.explorer.build
.venv/bin/python -B -m positive_lab.explorer.steer_build
node positive_lab/explorer/browser_test.cjs
node positive_lab/explorer/steer_browser_test.cjs
```

The browser tests run offline. They check for external requests, exercise all nine edits and all 25 target nouns, and verify controls, contrast and page width down to 320 pixels. Set `PREVIEW` to a different existing folder for each test to keep light and dark screenshots.
