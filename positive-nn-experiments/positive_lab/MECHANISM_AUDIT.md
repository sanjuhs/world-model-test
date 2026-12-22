# What the retrieval intervention establishes

**The final attention allocation can steer item choice on the fixed template.** How the model locates the queried owner remains open. I checked the saved [original](runs/mechanism/results.json), [tied retrieval](runs/tied_primary/results.json) and [tied intervention](runs/tied_mechanism/results.json) results against their source and checkpoint hashes. All matched. I also regenerated the [prompt groups](../curriculum/binding.py) without training.

## Where the answer enters

- [Clean evaluation](run.py) passes token IDs alone to a frozen model. Both candidate nouns occur in the story. Neither a marked answer nor a separate candidate list enters the model. The 250 training, 25 validation and 25 test noun pairs are disjoint. Every test query name has each noun as its answer exactly four times. A query-only rule gets at most 4%. The two prompts in every pair contain the same multiset of tokens and have different answers, so a deterministic bag-of-words rule solves zero complete pairs.
- **A three-position shortcut plus the query solves all 2,000 test prompts.** If the final name equals token 0, copy token 3. Otherwise copy token 8. Every 13-token prefix occurs once, so the original paired score alone cannot establish query dependence. The [four-question test](stress.py) repeats each story with both queries and reverses clause order. It defeats query-independent predictions while preserving this shortcut.
- [Head and unit selection](mechanism.py) uses validation. Test labels identify answer, distractor and absent masks for analysis. The owner-swapped donor supplies opposite-answer information. The same-slot donor is explicitly matched using the answer and changes the queried name. Neither is a label-blind control. The small unit effects concern score margins and leave dedicated concept neurons unproven.

## What is matched

The [direct swap and diversion](tied_mechanism.py) use only clean weights and known noun positions. Both debit the same noun. Per head and prompt, moved mass and Euclidean displacement agree within 6.4 × 10⁻⁸ across both matched comparisons. The donor diversion retains a potentially informative scalar. The direct comparison avoids that dependency.

Tied B chooses the distractor 99.84% after swapping versus 26.80% after diversion. Total noun attention across two heads differs sharply, 1.994 versus 0.107. Mean change in the mixed value vector is 7.900 versus 7.092. The receiving “the” precedes both nouns but can encode the first owner. The control matches weight displacement only. Tied signed also follows the swap.

## Scope of positivity

[Tied B](tying.py) and B use nonnegative forward values, including zeros. Training gradients remain signed. Divisive competition can suppress other units. C subtracts a threshold. In C and tied B, the raw per-head query Gram matrix and value transform are completely positive matrices. Each equals `F Fᵀ` for a nonnegative factor `F`. C’s tied feedforward derivative on a fixed active set before normalization also has this form. The [network](network.py) supplies no such guarantee for B’s divisive derivative, normalized causal attention or the whole model.

## A fresh benchmark

The [distance rescue](runs/offset_probe/README.md) shows why query length alone is insufficient. Independently vary owner-to-item gaps, clause order, query location and trailing text. Cross familiar distances with novel wording and familiar wording with novel distances. Query every owner in the same scene, counterbalance assignments and include at least three items. Then redirect equal mass to two different candidate nouns within the same scene, preserving total noun attention. Freeze the split and rule before training.
