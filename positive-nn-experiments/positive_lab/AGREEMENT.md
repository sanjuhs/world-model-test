# Does subject number still change the verb after another noun?

This exploratory check concerns the **language models**. The earlier intervention used a dedicated word memory with an explicit name slot. Here the models only see an ordinary text prefix. This protocol is fixed before reading any predictions on the new sentences. The earlier language and category results are known.

## Materials and scoring

Use the [generator](../curriculum/agreement.py) to cross concrete nouns with short prepositional phrases. Use every generated pair. The subject varies between a single token for the singular and a single token for the plural. The intervening phrase stays the same within a pair. Each phrase also has a singular and a plural version of its final noun. This crosses the earlier and later nouns independently. The vocabulary and training counts inform which nouns are eligible. Never select words, layers or seeds based on prediction results.

Freeze all 12 primary eight-layer models and the six exploratory tied models. Use seeds 101, 202 and 303. Compare with fresh, untrained networks of the same final shape for each seed. The untrained references start directly at eight layers with default thresholds. They are neither training checkpoints nor a growth simulation. No new training or calibration. Verify all trained weights against the saved final exam. Use only the final readout.

For a fixed pair, let m be the logit for “ is” minus that for “ are” at the last token. Call the two margins s and p, respectively for singular and plural subjects. Count a pair as correct only if s > 0 **and** p < 0. Ties fail. A method using only the last token must fail each pair. A method looking only at the first noun could succeed without learning syntax.

The primary model is B, which keeps the forward pass nonnegative. Require at least half of all suffixed pairs correct **in each of the three trained seeds** and a positive mean contrast D = s − p **for every suffix within each seed**. This is a practical screen, with no claim of statistical significance. All other models, bare subjects, comparisons between seeds, controls and individual layers are descriptive. Keep the full cohort regardless of the gate.

Report the two-choice accuracy by agreement or conflict with the last noun, the fraction with s > p, average D in nats, probability mass on the two verbs and how often the intended verb ranks first among all 4,096 tokens. This is a choice between two licensed continuations. Other words can also be natural next tokens. Use the bare prefix through the subject alone as a short-range diagnostic. Its verb can be predicted from just the previous token. Report all lemmas and suffixes. Repeated words and frames make the individual prompts statistically dependent.

## Interventions in the trained models

At each boundary 0–8, exchange only the subject rows between singular and plural versions of the same sentence. Rerun the remaining blocks. Zero denotes normalized input embeddings. Other positions keep their original values at the chosen boundary. In the control, replace the subject with the next lemma in the fixed list, cycling at the end and keeping grammatical number and the suffix fixed. Report the mean absolute movement of the margin for each edit. This control changes the word by a different amount in hidden space.

Let u be the new margin for the original singular and v that for the original plural. Report the subject contribution ((s − u) + (v − p)) / 2, the complementary contribution D minus this value, both directional changes and the interaction s + p − u − v. They quantify the effect on this particular output margin when following the remaining computation from this boundary. Signed contributions can cancel and can exceed D. Avoid ratios. A switch at a late boundary can travel through any of the blocks that remain. It cannot identify a particular neuron.

Check the following for every trained model.

- The two prefixes preceding the subject have identical states in both versions at each layer. The shared positions earlier than the subject cannot read it.
- At depth zero the edit exactly exchanges input identities. At depth eight the subject is no longer the output position and editing it has no effect. Untouched reruns preserve predictions at each depth.
- A bare prefix ends on the subject. Its causal state cannot depend on later tokens. Swapping the subject therefore swaps the bare predictions at all depths.
- Gains remain one. Check finite activations, frozen weights and thresholds. Check that the nonnegative models retain nonnegative hidden states under the edit.

Interpret the edits alongside the unedited choice. A visible shift in the verb score is weak evidence of a useful capability if both answers remain wrong or a single verb dominates. The subjects are familiar words, and a regular plural can have recognizable lexical associations. Nothing here tests general grammatical knowledge, concept isolation or the ability to write a sentence unaided.
