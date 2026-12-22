# Can divisive competition inherit C's retrieval result?

This is a new, exploratory check motivated by the strong result for C. We freeze it before training the following runs. It does not change the primary comparison.

**Question.** Can we dispense with the signed subtraction in C while keeping its repeated use of the same factors? Is a signed model with the same ties also competitive? Tying changes parameter allocation as well as the operator. Only the direct comparison of tied B against C changes the feedforward rule alone.

Use one fresh permutation of the noun split (data seed 2539) and five fresh training seeds 83, 97, 109, 127 and 149. Train each from scratch on the two-layout experiment. The word inventory is unchanged. Some pairs in this new test can have been seen by other, earlier models. They are disjoint within this study. Reuse exactly 1,000 steps at 64 examples, two 48-wide layers, two heads, 41,720 parameters, learning rate 0.007, final-answer-only loss. Every model sees exactly the same rows and question frames within a seed. Train the two familiar query lengths with equal numbers of batches. All models have a final name in the question. Previous batches alone calibrate C.

- Signed and B use the original untied projections.
- C is the threshold model with tied Q/K, a Gram value transform and tied feedforward factors.
- Tied B replaces the threshold in C with B’s squared, grouped divisive rule. Matrices, intermediate states and attention scores remain nonnegative. Competitive normalization can decrease the relative influence of a feature. The training loss, gradients and optimizer are outside the forward contract.
- Tied signed uses real-valued factors in the same shapes as C, ordinary ReLU, and the same ties. A real Gram matrix can have negative entries. This is a control for architectural choices, with different initialization, activation and optimization constraints.

Score all four questions correctly per scene, using unrestricted predictions among 50 words. The main outcome here is accuracy on the unseen combination of active and inventory layouts with the full original query. Report ordinary held-out groups, a novel 13-word prompt, and completely unseen lengths of 12 and 11 tokens separately. Each split has 500 groups over 25 noun pairs. Count a run as successful for this task at 90% complete groups. Require four of five successful runs to describe retrieval as repeatable. Report every seed. This experiment cannot establish general language ability, interpretability or a contribution from nonnegativity on its own.
