# Phase 0.5 · independent language, readout and retrieval decisions

This protocol keeps the completed [Phase 0 decision](runs/phase0/README.md)
intact. The separate legacy experiment is pausing at its matched seed-101
30M checkpoints. Its width pilot has only its final matched stage left.
No Phase 0.5 model exceeds width 64, four heads, eight layers or 128 context.
Both corpora use the existing tokenizer. All evaluation uses validation only.

## Independent decisions

1. **A · semi-nonnegative language model.** Pair the existing Transformer
   and semi-nonnegative model for seeds 101, 202 and 303. Keep the original
   shuffled order, 8,102 updates, optimizer and token budget exactly. The
   primary paired comparison is v1 prose loss. Report each seed and mean
   paired change in nats, including overall and v2 prose changes. Count a
   replicated direction only if all three pairs favor the same model. A
   candidate for an independent v2 training pilot needs the language,
   deep attention and state/context checks below, and positive matched
   passage effects on all three seeds. A failed strict arm or separate
   supervised retrieval comparison cannot veto this language pilot. Report
   exact changed-answer results even if those effects pass. Advancing to
   a data pilot establishes neither comprehension nor interpretability.
2. **B · strict models.** For each strict architecture cross a trainable
   log-count bias versus a frozen zero vector with 0 or 3% training label
   smoothing. Reuse the seed-101 Phase 0 reference, verifying the full
   budget and hashes. Six new fits use the identical initial non-bias
   parameters and shuffle. The intervention combines initial conditions
   and trainability. Its effect cannot be attributed to initialization alone.
   Report changes on original exercises including rare tokens (fewer than
   500 v1 training occurrences), prose and all validation targets, plus
   v2 scores before dropping any variant. Compare both main effects and
   their interaction on the CE scale. Rank configurations for follow-up by
   raw v1 CE, flag any worsening in prose, v2, or context, and require paired
   replication before claiming an improvement. One seed is a screen.
3. **C · supervised retrieval.** Independently test both attention ties,
   two complementary hybrid assignments and both signed-backbone controls.
   All strict attention matrices use density 0.05. Preserve the same
   starting tensors for common weights and the same ordering of training
   examples. All arms receive two passes (3,122 updates). These are new
   models with a separate word vocabulary. A pass requires at least 361 of
   450 three-owner validation scenes, each with all six answers correct
   on the short unseen question. Report per-answer and owner-cycle outcomes,
   including the middle position. This is a single-seed architecture screen.
   Unequal parameter counts and the initialization of tied projections
   limit mechanistic attribution.

## Language checks

* **Language** requires v1 PPL below 55 overall and 30 on prose and below
  the corresponding smoothed v1 bigram. Every validation loss uses ordinary
  cross-entropy without training label smoothing or temperature fitting.
* **Deep attention** requires median effective VO rank over layers 2–8
  above 5 and training-mean replacement ΔCE above +0.25 for layers 2–8
  and +0.15 for layers 3–8. Keep the minimum rank as a diagnostic. The
  revised rule is informed by seed 101, so show seeds 202 and 303 separately.
* **State and context** requires final uncentered effective rank above 10
  and eight-token matched gain at least 0.020 overall and positive in prose.
* **Passage effect** requires both a positive exact-match difference and a
  positive whole-answer log probability difference between intact and
  length-matched shuffled passages on the same 2,909 v1 questions. Report
  both-correct counts on 139 changed-answer pairs separately. The same
  v2 held-out distribution is used for all models, with 636 social and
  comprehension questions in 306 families. Choice and free generation
  are distinct. Report full-family success.

These are thresholds for a screening decision. No grid search on validation
can provide an independent test claim. The user approved Phase 0.5, with
larger width and 50M training deferred. A future 128-wide eight-head
Transformer or semi-nonnegative model would have 2,627,712 parameters.
