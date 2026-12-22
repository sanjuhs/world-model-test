# Joint review · Phase 1.5

**Keep scaling on hold. Retain ordinary signed ReLU as the prose reference.** The two seed-101 interventions missed the original screen. Neither merits replication. A learned copy component succeeded on one artificial grammar and proved fragile on the same underlying questions. Keep it as a diagnostic.

[Decision and tables](README.md) · [All 306 validation families](index.html) · [Exact scores](language.json) · [Balanced diagnostic](balanced/README.md)

## How Gemini’s review affected the work

I coordinated with the existing Neural Network Experiment Roadmap conversation through the local bridge. Gemini reviewed the plan and interim results in read-only mode. The experiments ran in the shared workspace. No private chat transcript is included.

* Gemini proposed a +0.02-nat prose tolerance. I kept the stricter predeclared comparison and checked sensitivity. Neither arm passes either version. The control, answer and contrast models solved 0, 3 and 0 complete v2 families, respectively, and zero v1 pairs each.
* We checked full-window candidate alignment, including EOS and unequal suffix lengths. There is no ordinary next-token loss on wrong answers. I audited clipping on a fixed systematic sample. High clipping coincides with QA batches. Its causal effect has yet to be tested.
* Gemini identified self access and the choice of tied heads as possible confounds. The fixed middle-head supplement and full Q/K sharing with two strict-past heads also failed. None of the five signed runs got a single complete scene. A single seed and combinations of changes leave several explanations open.
* Gemini proposed matching name lengths and testing both roles at two depths. The narrow copy experiment followed both failures. Prompting the model about both foods removes the requester shortcut. Four exact answers per group prevent a fixed answer from passing.

## What the positive control means

The copy comparison gives both models the same frozen eight-layer base, an extra training pass and a causal pointer. One has 104 additional weights on explicit word equality. The ordinary pointer got zero complete groups. With those weights, the model solved 600/600 groups with familiar names and 594/600 with new answer names. Zeroing the weights again gave zero. This is evidence for the use of the match signal on these templates. It leaves open how to learn a reliable relation without that signal.

The strongest warning is the token “the”. It appeared in neutral training prose. Insert it before foods in the story and complete successes fall to 0/600 and 1/600. Insert it before the food in the question only and the counts are 563/600 and 575/600. The mechanism depends on where the words appear. Prefix-only replay excluded accidental access to future answers.

## Recommended next decision

On the small owner-retrieval task, first reproduce the earlier two-layer signed implementation and the current decoder on **identical seed-101 rows, order, budget and validation scenes**. The historical 99.56% three-owner brief figure is a five-seed median from an earlier experiment. Only three of those five signed runs reached its strong threshold. That history is a lead, and cannot substitute for a matched control.

If the gap reproduces, start with one change at a time. Check the optimizer schedule on the current model, then residual normalization, then readout normalization and initialization. Keep paired starting weights wherever possible. Test any improvement on both the existing owner gate and fresh balanced wording variations without supplying a word-equality feature. Keep QA role balance and name exposure as separate changes when returning to the corpus. The official v2 family, v1 transfer and prose measures remain necessary for scaling.

No benchmark was promoted into the training corpus. No future job or automatic Gemini loop is scheduled.
