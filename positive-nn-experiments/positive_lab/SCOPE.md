# Can separate address and content vectors fix the owner task?

The [variable-length experiment](runs/varied/README.md) exposed a severe failure. The original tied B solved zero complete scenes with short, unfamiliar questions across all five mixed-training runs. This follow-up **changes the architecture**. It is an explicitly structured associative memory for one-word retrieval. It is neither a fix to the original B decoder nor a measure of general language ability. The comparisons below are set before training the new cohort.

## Architecture

Associate every token with an address built from the words that precede it. Each preceding word contributes a learned vector times a learned nonnegative scalar. Normalize the sum. Compare this address with the learned vector of the final query word. Combine that similarity with a learned per-word preference to get attention over prior tokens. Average the selected tokens’ separate content vectors and predict over the full vocabulary with an independently trained readout. No item positions, owner markers or labels are passed to the network. The final word is always the queried name. This task-specific design builds in a preference for matching a word in context, and the address and content pathways are deliberately separate.

Use three address ranges, each with fully nonnegative and signed vectors.

- **All** includes every earlier word in the prompt.
- **Six** includes the preceding six words. This hand-chosen window covers the training gaps. A gap of seven should expose its limit.
- **Sentence** includes only previous words since the last period. The period is a hard boundary supplied by the architecture. A sentence containing two people should expose its limit.

Use 48 dimensions, a learned priority and context strength per token, and shared key and query embeddings. Program the mask with token indices and punctuation. Model scores, exponentiation, division, weighted sums, states and output logits are nonnegative for the positive arms. Signed models use the same ranges, scalar constraints and vector norms with signed vectors. These learners do not use the grouped competition or tied feedforward blocks of B. Keep two standard two-layer controls, tied B and signed, trained on the same data. They use more parameters and different computations.

## Design and decision rule

Start from random parameters for seeds 331, 347, 359, 373 and 389. Match training streams across arms within a seed. Use the [new benchmark](SCOPE_DATA.md) with a fresh noun-pair split. Each run trains once on 99,900 mixed-length, one-answer prompts, batches of 64 including the partial last batch. Use AdamW at 0.007 with weight decay 0.001, gradient norm clipping at 1 and projection after each step. No early stopping, checkpoint selection or manual answer overrides. Only after the full cohort is saved and verified, score a single final checkpoint per run.

The **primary comparison** is nonnegative sentence versus nonnegative all on the short unseen query at three owners. Report the paired change in percentage of completely solved scenes and the number of seeds improved. A scene passes only when every owner query in both orders is correct. Require at least 90% of scenes solved on four of five seeds for repeatability. Require a positive median paired change and improvement on four seeds to support a range benefit. No significance claim.

Report all secondary conditions, including a four-owner extrapolation, gaps of six and seven words, a coordinated clause without the original sentence boundary and matched changes to two owners leaving the third unchanged. On ordinary three-owner short questions, also report the randomly initialized network, zeroing the query similarity and removing the learned preference. A query-blind model cannot solve complete scenes. Audit floating operation outputs on every clean short three-owner prompt for the nonnegative memories. Store all seed outcomes and show a fixed prompt in the report. The new grammar, manually defined range and one-word objective limit the conclusions.
