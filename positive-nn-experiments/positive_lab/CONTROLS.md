# Separate effects of the curriculum, depth growth and early losses

**Exploratory, frozen before running the controls.** The primary study trains signed, A, B and C from scratch. For these extra comparisons choose signed as reference, B for its nonnegative forward computations and C for the tied factors. Reuse seeds 101, 202 and 303. Run all conditions on the same machine until the local deadline. Compare like seeds only and identify any unfinished cells. Keep primary checkpoints intact.

| Training condition | Layers across four phases | Extra prediction loss | Batch order |
|---|---|---|---|
| growing64, reference | 2, 4, 6, 8 | 20% on one earlier layer | Easy to hard with replay |
| last64 | 2, 4, 6, 8 | None | Same as reference |
| fixed64 | 8, 8, 8, 8 | Same as reference | Same as reference |
| mixed64 | 2, 4, 6, 8 | Same as reference | All stages mixed |

Each contrast is against the reference. For every seed and condition, train on all 10,001,748 targets once. Preserve intact minibatches and equalize the number of updates and supervised tokens in every phase. Mixed training shuffles batches globally and swaps batches to hit each phase quota. Membership in a phase depends on batch size and order, never predictions. Preserve all four learning rate restarts. Report actual source-stage counts and the permutation hash. Numbers at intermediate phases use the matching validation lesson even for the mixed schedule, which will have already seen later lessons.

The principal comparison here is final, eight-layer, stage-four **validation** cross-entropy in nats per token. Report mean paired changes and individual seeds. Secondary checks are earlier exit losses, free short answers, and final held-out performance after the main cohort completes. Test results will never choose a checkpoint. The fixed-depth control gets more computation and early layers start from different random draws where shapes differ. This design measures practical effects at equal tokens and updates, with no compute-matched claim. No combination of these runs establishes a scaling law.
