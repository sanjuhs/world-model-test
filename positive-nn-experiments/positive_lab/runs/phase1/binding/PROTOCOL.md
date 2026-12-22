# Binding controls fixed before training

Seed 101 uses the original Track C shuffled 99,900 examples twice in the same order and one 3,122-update schedule. The primary score is three-owner brief validation scenes solved in both orders at the final update. Passing requires at least 361 of 450 scenes. Counts after one pass, middle-position accuracy, owner cycling and four-owner extrapolation are secondary. Use the Phase 0.5 checkpoints and fixed validation rows as references. Keep all test data closed.

* **Independent keys with equal starts.** Start from the independent strict model. Copy each Q into a separate K before constructing AdamW. Check that all eight layers have independent storage, the initial logits match the permanently tied model exactly and the weights diverge after updating. Leave both value and output factors independent.
* **Semi with prompt prediction.** Keep the existing RoPE model, initialization, projection and answer objective. Use mean answer cross-entropy plus **0.25 times mean next-token cross-entropy on prompt tokens**. Compute the two means separately in each batch. The auxiliary loss covers each real adjacent input pair once. Exclude padding and the answer label from that loss. No search over coefficients.

These supervised runs compare training choices on one seed. They do not diagnose a particular optimization saddle or test general language-model comprehension.
