# Can a nonnegative network learn who kept what?

22 Dec 2026, 09:46 AM IST · 63 full-corpus runs on local CPUs · 45 with test scores and 18 validation-only follow-ups · $0 in new GPU rentals

**Yes, on a narrow task.** A two-layer model with a fully nonnegative forward pass learned to retrieve the right item for a named person in all five training runs. Swapping attention between the two item positions reliably changed the answer. Removing a single word exposed a severe sensitivity to word position. General reasoning and cleanly isolated concepts remain unproven.

**Decision.** Keep the next budget small. Show the owner swap, the attention intervention and the wording failure together. Before renting a larger cluster, require reliable transfer to unseen prompts and competitive next-token loss against the signed model.

[Inside eight nonnegative layers](LAYER_EXPLORER.html) runs the actual language model B. Compare all three seeds before and after the grammar lesson. You can inspect every learned weight, read both attention heads and change a single activation. For “The bird by the trees”, silencing the largest first-layer activation at “bird” changes the final verb score difference by only about 0.0001 nats in the first pretrained model.

All [19,968 verb choices](positive_lab/explorer/layer_parity.json) matched the saved results. Five of 39,936 individual verb ranks in the full vocabulary differed. The largest score discrepancy for either verb was below 0.000035.

[Redirect a name](NAME_EXPLORER.html) · [Inspect a word](WORD_EXPLORER.html) · [How the demos work and source history](positive_lab/explorer/README.md)

The two word-memory demos run offline. Their predictions matched the saved models in [90,000 name tests](positive_lab/explorer/steer_parity.json) and [7,500 word tests](positive_lab/explorer/parity.json). This checks implementation accuracy on the same examples.

## The corpus

**10,001,748 training tokens in 178,994 records.** Four stages introduce objects, speakers, quantities, motives and multi-step problems. A hundred nouns recur in eleven types of lessons. About 40% of the tokens come from selected TinyStories passages and 60% from programmatically written exercises. Validation contains 256,834 tokens and test contains 257,515. All 25 data hashes passed. No exact normalized prompt crossed splits.

> June kept the banana. Ada kept the plum. What did June keep?
>
> **banana**

Short answers account for just 5.29% of training targets. A color-count rule got 51/51 statement labels right on validation, and a position rule got 54/54 belief locations. Twelve plots cover all 1,059 creative writing training examples in one task. We cannot use high scores on these templates to infer understanding of lying, belief or originality.

[Read actual lessons](corpus_v1/PREVIEW.md) · [Full curriculum](CURRICULUM.md) · [Data files](corpus_v1/data/) · [Integrity checks](corpus_v1/audit.json) · [Shortcut audit](positive_lab/corpus_review.md)

## The controlled owner swap

This separate test directly teaches the answer on a small, synthetic vocabulary. For example, “Nina kept the apple. Tom kept the grape. Item kept by Nina …” should produce **apple**. Swap just the names in the story and the answer must become **grape**. This is a different model and objective from predicting every token of the curriculum.

A subtracts a firing threshold before ReLU. B uses only nonnegative values in the model forward pass, including its divisive competition. C reuses nonnegative factors for selected matrices but retains the signed threshold difference. C’s mathematical guarantee applies only to selected operators. Gradients and optimizer updates are signed throughout training.

| Model | Answers right | 17 | 29 | 41 | 53 | 67 | Strong runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Signed | 9,912 / 10,000 | 99.8% | 92.4% | 100.0% | 99.9% | 99.7% | 5 / 5 |
| A · threshold | 6,944 / 10,000 | 0.1% | 0.0% | 0.0% | 98.5% | 97.4% | 2 / 5 |
| B · competition | 6,955 / 10,000 | 0.5% | 0.0% | 96.6% | 99.2% | 0.1% | 2 / 5 |
| C · tied threshold | 9,999 / 10,000 | 99.9% | 100.0% | 100.0% | 100.0% | 100.0% | 5 / 5 |

The five seed columns give the percentage of **pairs** answered correctly. A strong run needs at least 90% of pairs and 95% of individual questions. Four strong runs out of five qualified as repeatable under the [protocol](positive_lab/PROTOCOL.md). Every model had 41,720 parameters, two layers and 600 updates. Each training seed was evaluated on the same 2,000 prompts, covering just 25 held-out noun pairs. The model could choose any of 50 words. A first-item rule gets half the individual answers and zero pairs.

### What made the answer change?

In C, exchanging how the last two attention heads split their weight between the two items made **all 10,000 predictions select the other item**. A same-answer control retained 9,999 correct. The intervention borrows a signal from the opposite answer and changes more attention than the control. It identifies a way to steer the final choice. The process that found the right owner is still open.

Silencing four noun-selective units weakened C’s answer margin by 0.609 logits on average, versus 0.002 for unrelated units. Accuracy stayed at 99.99%. Removing the entire feedforward update still gave C at least 99.9% paired success in every run. Removing attention left all four designs at zero complete pairs. Every primary network used all its feedforward units somewhere on the test prompts. Activity alone is a weak test of usefulness.

[Interventions and controls](positive_lab/runs/mechanism/README.md) · [All 20 checkpoints and scores](positive_lab/runs/primary48/) · [Scale and transfer tables](positive_lab/RETRIEVAL.md)

### The failure that matters most

Ask about both people and then reverse the clauses. Across 1,892 distinct stories, C’s median score for getting all four answers right was 100%. Shortening “Item kept by Nina” to “Item by Nina” dropped it to **0.053%**. Keeping the shorter words but restoring the original position numbers recovered 100%. The signed model retained 94.87% on the shortened question.

Training C with two question lengths recovered 100% median on new wording at a familiar length. At two unseen shorter lengths the median was zero. Removing the second layer’s distance preference recovered 27.96% at 12 tokens. The signed control reached 99.42% there. The effect depends on how the question is phrased and positioned.

[Frozen model stress test](positive_lab/runs/controls/stress.json) · [Length training](positive_lab/runs/distance/summary.json) · [Distance controls](positive_lab/runs/spacing/README.md)

## The fully nonnegative result

**Tied B** combines B’s divisive competition with C’s shared matrices. It uses no threshold subtraction. Every measured floating-point output in the forward computation was finite and nonnegative across 10,000 evaluations. Five of five runs passed the original fixed-wording criterion. On 1,000 pairs of prompts per seed, the median was **99.9% of pairs solved**, with a range of 99.5% to 100%. The signed model with the same ties also passed five of five. This follow-up reused the original task after seeing the first results.

**A controlled intervention.** Without an answer key or donor story, exchange the attention weights of the two items in both final heads. Tied B now picks the other item 99.84% of the time. Divert the same weight to an earlier word and it picks the other item only 26.80% of the time. These changes match the amount of attention moved. They still differ in the vectors carried by that attention. A separate donor intervention borrows the relative split from the swapped story.

**A sharp limit.** Ask about both owners, reverse the clauses and ask again. Tied B’s median fraction of stories with all four answers right was 99.95%. Deleting “kept” from the question brought every seed to zero complete stories. Restoring the original position numbers brought the median back to 99.95%. On a fresh noun split with varied training lengths and mixed clause layouts, just two of five tied B runs passed. Tied signed passed all five.

[Forward audit and all seeds](positive_lab/runs/tied_primary/README.md) · [Matched intervention](positive_lab/runs/tied_mechanism/README.md) · [What the intervention controls](positive_lab/MECHANISM_AUDIT.md) · [New split and layout transfer](positive_lab/RETRIEVAL.md)

### What happens with more people?

A separate run trained on two and three owners and three question lengths. Each entry is the median percentage of 400 scenes where every owner was answered correctly in both orders. “by NAME” is shorter than every training question. Four owners is a new count. The first column describes the second layer’s position preference.

| Position bias | 3 owners, full | 3 owners, by | 4 owners, full | 4 owners, by |
| --- | ---: | ---: | ---: | ---: |
| learned | 100.00% | 0.00% | 99.25% | 0.00% |
| constant | 100.00% | 31.75% | 100.00% | 20.00% |

[More owners and shorter queries](positive_lab/runs/transfer/README.md)

**Which layer was sensitive to position?** We left the words “by NAME” and the story unchanged. We increased the final query’s distance to the story by two positions, the length of the missing words. For tied B with three owners and learned position preferences, median complete-scene performance went from 0.00% to 0.00% with the correction in layer one, 97.25% in layer two, and 100.00% with both corrected. The test uses a known question boundary. It diagnoses the failure on existing prompts. Transfer without this help remains unresolved.

[Thirty frozen checkpoints and distance controls](positive_lab/runs/offset_probe/README.md)

### Can more varied sentences reduce position errors?

Two matched training streams use the same 99,900 assignments, questions, targets and word frequencies. In one stream the clauses in a story reuse a form. In the other, the clauses vary in both wording and length. All models answer questions about the same 450 new mixed-form scenes. “Item handled by NAME” is shorter than any question used in training. A scene passes only if all three people are answered correctly in both orders. Five new seeds were paired across training conditions.

| Arm | Uniform median | Mixed median | Median change in points | Improved | Mixed at least 90% |
| --- | ---: | ---: | ---: | ---: | ---: |
| tied_B | 0.00% | 0.00% | +0.00 | 0/5 | 0/5 |
| tied_signed | 29.33% | 60.00% | +30.67 | 3/5 | 0/5 |
| B | 0.00% | 0.00% | +0.00 | 0/5 | 0/5 |
| C | 0.00% | 0.00% | +0.00 | 0/5 | 0/5 |
| A | 0.00% | 0.00% | +0.00 | 0/5 | 0/5 |
| signed | 99.56% | 99.56% | +0.00 | 1/5 | 3/5 |
| constant_B | 0.00% | 0.00% | +0.00 | 1/5 | 1/5 |

The planned comparison is tied B. Constant B fixes its second-layer distance preferences. The other arms are secondary. The final name still marks the query, so following the name to the next noun remains a valid shortcut. [All layouts and counts](positive_lab/runs/varied/README.md) · [Plan](positive_lab/VARIED.md)

**Does steering still work?** Move attention from the most attended item to each of the other two items in turn, keeping total item attention fixed. On the three-person short questions with mixed training, the median share of prompts that followed both edits was 4.11% for tied B and 92.93% for tied signed. This includes the original mistakes. The two-item result did not transfer reliably.

[Redirecting attention to two different nouns in the same scene](positive_lab/runs/three_way/README.md)

## Learning which item belongs to whom

We trained a separate 9,052-parameter nonnegative memory. Each word gets an address from the preceding words in its sentence. It compares the last name in the question with those addresses and reads the answer. The last position is reserved for the name. A version using all preceding words also solved 450/450 original three-person scenes in every seed. Explicit sentence boundaries gave no benefit on that comparison.

On fresh noun pairs, it solved **100.00%** of three-person scenes and **100.00%** of four-person scenes. After exchanging two names, **100.00%** of three-person scenes had all twelve answers right across the two versions. The signed memory scored 100.00% on the original three-person scenes. These are five-seed medians across 450 scenes per condition.

> Kai lifted the bell. Mia put away the book. Lina gently put away the hat. item handled by Kai
>
> First seed predicted **bell**. Expected **bell**.

> Mia lifted the bell. Kai put away the book. Lina gently put away the hat. item handled by Kai
>
> First seed predicted **book**. Expected **book**.

| Arm | Three | Four | Gap six | Gap seven | Joined |
| --- | ---: | ---: | ---: | ---: | ---: |
| positive_sentence | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| positive_six | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% |
| positive_all | 100.00% | 100.00% | 100.00% | 100.00% | 99.78% |
| signed_sentence | 100.00% | 100.00% | 100.00% | 100.00% | 92.44% |
| signed_six | 100.00% | 100.00% | 100.00% | 0.00% | 99.56% |
| signed_all | 98.44% | 82.22% | 98.67% | 98.44% | 92.22% |
| tied_B | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| signed | 99.33% | 98.00% | 18.89% | 13.33% | 99.33% |

Gaps count positions from person to object. Joined replaces a single period with “and” while keeping the word positions fixed. The last two rows are two-layer decoders trained on the same assignments. The study changes architecture and introduces a strong assumption about the query. It cannot show a general advantage from positivity.

[Investigation and hashes](positive_lab/runs/scope/README.md) · [Design](positive_lab/SCOPE.md) · [Data and controls](positive_lab/SCOPE_DATA.md)

**When one person handled two items, this result disappeared.** The original model solved zero of 450 scenes in every run. It had been trained on one item per person. Changing the verb in the question rarely changed its prediction. [Test with two actions](positive_lab/runs/action/README.md)

**A new training comparison.** A new memory trained from scratch on a separate dataset with four facts per story. It receives the question separately and adds its word vectors without using their order. The nonnegative model trained with two items per person solved 100.00% of scenes where one person and verb had never appeared together in training. The one-item training control also solved 100.00%, so repeating people during training gave no gain. Both controls that read just the final name scored zero complete novel scenes. Each figure is a five-seed median over 400 scenes, each requiring eight answers. [Learning the action](positive_lab/runs/compose/README.md)

### Do the object names depend on separate units?

In the single-item memory we used validation data to select a different set of output features for each noun. Removing four out of 48 dropped target recall by 39.90 percentage points on average. **No noun met the four-feature criterion in four of five runs.** Removing eight, a secondary test, eliminated recall of all 25 targeted nouns when each was tested separately. Accuracy on the other nouns stayed unchanged. Matched control edits did not cause the loss. [What changed](positive_lab/runs/word_units/README.md)

These coordinates are in the retrieved content vector just before decoding, where a word can be represented directly. The masks can overlap, and different runs can assign different coordinates. The eight-coordinate edit removed 90.23% of the target’s squared signal compared with 2.04% for its pooled-activity control. The signed model lost no recall under this edit. The original models also differed in how sparse their initial weights were. A concentrated output code does not by itself show a dedicated semantic circuit.

**Does positivity matter after matching initialization?** We fixed the eight-coordinate test before fitting 20 new models on a fresh split. Both models in each pair began with exactly the same weights. One could learn negative entries. All 20 models got every original question right. A noun passed when at least four seeds lost at least 50 points of recall, lost at most five points on other answers and lost 25 points more target recall than the control edit.

| Starting weights | Nonnegative throughout | Negative values allowed |
| --- | ---: | ---: |
| Dense | 9/25 | 0/25 |
| Sparse | 25/25 | 1/25 |

The dense nonnegative runs lost 62.50 points of recall for the targeted noun on average with no accuracy drop on other answers. The control matched pooled activity. It removed only 4.46% of the target signal energy compared with 77.91% for the selected coordinates. Projection and the choice of initializer changed concentration in this architecture. The sparse initializer also changed the weight distribution and boosted individual entries. [Initialization control and exact thresholds](positive_lab/runs/init_control/README.md)

### Can a boost steer the answer before retrieval?

We froze the same 20 word memories and created 500 new pairs. In each pair two people trade objects. A third person keeps the same object. We always ask about this third person. Before attention runs, we boost the question with the eight largest entries by magnitude from another person’s learned name vector. That person is specified in advance. The edit uses no object label and leaves all weights unchanged.

> Nina put away the banana. Kai lifted the bell. Hugo lifted the apple. item handled by Hugo
>
> Kai put away the banana. Nina lifted the bell. Hugo lifted the apple. item handled by Hugo

In this first pair, the first dense nonnegative model originally answered **apple / apple**. Boosting Nina made it answer **banana / bell**. This is deliberately wrong for the original question. To count as a successful intervention, both original answers must be right and both edited answers must track the named person’s changing item.

Across five dense nonnegative runs, the boost redirected **96.92%** of pairs, versus 3.76% for a rotation that preserved the added vector’s length. Boosting a name missing from the story preserved 95.20% of pairs. Dense signed models also redirected 94.44%. The architecture supplies an explicit query slot. The result shows causal control over a known lookup, with little evidence here for a unique advantage of nonnegativity. [Paired steering test](positive_lab/runs/owner_steering/README.md) · [Protocol](positive_lab/OWNER_STEERING.md)

## Can the same designs learn from stories?

**48 of 48 primary training stages saved.** Each of four models trains from scratch with three seeds. Each complete run sees all 10,001,748 tokens once. The shared vocabulary has 4,096 tokens. Adding two blocks at a time grows the model from 590,337 to 656,385, 722,433 and 788,481 parameters. Earlier layers keep learning. The last layer gets 80% of the prediction loss and one randomly chosen earlier layer gets 20%. Training uses only previous batches to update firing thresholds.

### Held-out language results

Every row covers all 257,515 test targets. Smaller perplexity means the next token was less surprising. The model rows average three final eight-layer runs equally. Each seed combines stages by token count before converting to perplexity. The exercise measure includes question text.

| Model | Perplexity | Story prose | Exercises | Next token correct |
| --- | ---: | ---: | ---: | ---: |
| unigram | 489.47 | 460.66 | 509.59 | 7.04% |
| previous-token | 62.07 | 40.82 | 81.98 | 29.83% |
| signed | 44.54 | 17.46 | 82.97 | 46.07% |
| A | 100.90 | 46.70 | 168.44 | 36.90% |
| B | 123.94 | 53.77 | 216.28 | 35.72% |
| C | 76.22 | 42.98 | 111.53 | 37.41% |
| tied_B | 85.47 | 43.24 | 134.47 | 37.05% |
| tied_signed | 56.14 | 23.69 | 99.59 | 43.00% |

[Results by seed and stage](positive_lab/runs/final_exam/README.md) · [Test gate and frequency baselines](positive_lab/final_exam.py)

### Can it answer whole questions?

All 3,086 short held-out test questions count. Exact answers must include the correct punctuation and end marker. All 202 groups require every related answer to be correct. The frequency baseline gets the task category as a hint and emits the most common training answer for it. The models receive only the prompt. Scores are means over completed seeds.

| Predictor | Seeds | Exact | Whole groups |
| --- | ---: | ---: | ---: |
| Task majority | — | 10.17% | 0.00% |
| signed | 3 | 13.52% | 3.30% |
| A | 3 | 3.08% | 0.17% |
| B | 3 | 4.27% | 0.00% |
| C | 3 | 4.87% | 0.00% |

[All tasks and lessons](positive_lab/runs/qa_exam/test/README.md)

### What changes as the network grows?

Mean final-exit validation perplexity for each lesson. Compare models **within** a column. Each column uses different text. Parentheses give the number of finished seeds. Silence counts feedforward units that never exceeded 0.000001 on any scored token, summed over the latest stage shown for each model. The unit count includes all its layers and completed seeds.

| Model | 2 layers | 4 layers | 6 layers | 8 layers | Silent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Signed | 79.21 (3) | 52.67 (3) | 44.72 (3) | 49.33 (3) | 5 / 3,072 |
| A · threshold | 103.06 (3) | 91.80 (3) | 96.92 (3) | 108.77 (3) | 0 / 3,072 |
| B · competition | 111.12 (3) | 98.64 (3) | 114.07 (3) | 137.09 (3) | 0 / 3,072 |
| C · tied threshold | 112.05 (3) | 79.53 (3) | 74.79 (3) | 79.40 (3) | 0 / 7,680 |

[Progressive trainer](positive_lab/progression.py) · [Training curves and exit-by-exit validation](positive_lab/runs/growing64/)

### Betty and the red dog

> Betty has a jar of sugar. Sam is her brother. Betty hides the jar in a box. Red is a little red dog. Red taps the box with his paw. Sam looks inside.

**What was Betty keeping?** The expected answer is sugar. Below are the first seed’s unedited continuations at 8 layers, trimmed at 16 tokens. We reserved Betty, Sam and sugar from training. This is a difficult transfer probe. The other columns count exact answers including punctuation and the stop token across 126 short diagnostics and a separate 64 familiar-format validation questions. The final column allows two answer candidates and requires getting both assignments right.

| Model | Betty response | Exact / 126 | Items / 64 | Both / 32 |
| --- | ---: | ---: | ---: | ---: |
| signed | `pencil.` | 5 | 17 | 1 |
| A | `the cat.` | 0 | 0 | 0 |
| B | `was sad.` | 1 | 0 | 2 |
| C | `a little bird.` | 2 | 0 | 1 |

[All model responses and per-layer scores](positive_lab/runs/exams/growing64/) · [Scoring definitions](positive_lab/examiner.py) · [Diagnostic prompts](corpus_v1/diagnostics.jsonl)

### What did layered learning contribute?

Each control changes one choice. The table gives the change in stage-four validation loss in nats per token relative to growing with early losses, paired by seed. Negative values favor the alternative. The fixed network spends more compute. Every full comparison uses the same 8,102 updates and the same targets.

| Control | Signed | B | C |
| --- | ---: | ---: | ---: |
| Only the last layer predicts | +0.076 / +0.079 / -0.015 | +0.098 / +0.090 / -0.057 | +0.133 / +0.151 / +0.068 |
| Eight layers throughout | -0.061 / -0.028 / -0.075 | +0.464 / +0.324 / +0.232 | +0.002 / +0.143 / +0.111 |
| Mixed lesson order | -0.005 / +0.082 / +0.067 | -0.051 / -0.250 / -0.321 | +0.010 / +0.179 / +0.081 |

Entries are in seed order 101, 202, 303. [Control plan](positive_lab/CONTROLS.md) · [Shuffle verification](positive_lab/runs/mixed64/schedule.json)

### Should we keep the curriculum?

Keep depth growth and lesson order separate. Growing from two layers helped B and C on fourth-lesson validation in all three seeds. The signed model did better with all eight layers from the start. Predicting at earlier layers helped C on every seed. B and signed showed mixed results on that check.

Mixing the lessons helped B on the planned last-lesson measure and hurt C. On the secondary test pooling all four lessons, shuffling improved all three models in every seed. For C and signed, improvements on the first three lessons outweighed worse average performance on the last. This could reflect how recently each lesson appeared.

| Mean pooled test perplexity | Growing, staged | Final loss only | Fixed depth | Shuffled lessons |
| --- | ---: | ---: | ---: | ---: |
| signed | 44.54 | 45.92 | 43.13 | 41.41 |
| B | 123.94 | 125.94 | 181.97 | 88.61 |
| C | 76.22 | 84.90 | 80.85 | 69.71 |

[Matched controls](positive_lab/runs/control_audit/README.md) · [All 45 models and two baselines](positive_lab/runs/final_exam/README.md). We verified 180 training records and all 45 final weight files against the saved scores. Each run used the same number of targets. Summed training-stage time was 5.28 hours for these 45 runs. Jobs overlapped, so that sum exceeds elapsed time. It excludes the separate ablations and evaluations.

### Can we recognize an apple as food from the hidden states?

An external classifier learned eight categories from other nouns. We tested it on different words and sentence frames, including “Maya saw the apple in the picture.” Each noun was held out from its classifier’s examples. The underlying language model had already seen these words. The primary measurement is the final period, four tokens after the noun. All scores average three seeds.

| Model | Input noun | Noun at layer 1 | Noun at layer 8 | Period at layer 8 | Period after template adjustment |
| --- | ---: | ---: | ---: | ---: | ---: |
| signed | 63.5% | 51.0% | 33.3% | 14.1% | 28.1% |
| A | 36.5% | 38.5% | 19.3% | 12.5% | 16.7% |
| B | 38.5% | 38.0% | 16.7% | 15.6% | 26.6% |
| C | 30.7% | 27.6% | 20.8% | 14.1% | 19.8% |

Chance is 12.5%. Using just four training counts per noun recovered 29.7% of categories. The primary score stayed below this baseline in every model. Allowing the classifier to adjust to the test sentence frames changes the result substantially for signed and B. This experiment measures how easily a signal can be read under specific conditions. A poor score does not rule out other representations. [All layers and seeds](positive_lab/runs/noun_probe/README.md) · [Protocol](positive_lab/NOUN_PROBE.md)

### Does changing one noun change the verb?

We asked the frozen language models to choose between “is” and “are” after phrases such as “The bird by the trees” and “The birds by the trees”. We crossed 40 subject pairs with 16 phrases. The subject changes by a single token. Both choices must be correct to count a pair. A positive shift means that switching from plural to singular increased the relative score of “is”, even if the preferred word stayed the same.

| Model | Complete pairs | Final noun agrees | Final noun conflicts | Positive shift |
| --- | ---: | ---: | ---: | ---: |
| signed | 7.19% | 70.83% | 30.99% | 53.75% |
| A | 1.04% | 56.51% | 40.47% | 42.66% |
| B | 1.51% | 61.93% | 35.68% | 35.16% |
| C | 5.62% | 55.62% | 47.97% | 77.71% |
| tied_B | 5.83% | 52.92% | 51.67% | 62.92% |
| tied_signed | 7.29% | 60.42% | 42.50% | 60.31% |

The two middle columns score individual choices. No B seed passed the required 50% complete pairs with a positive average shift for every phrase. C often moved in the right direction, but rarely chose both verbs correctly. Swapping only the subject’s hidden state affected the scores most at the input for B and C on average. A model following the first noun could solve this test without learning general grammar.

[Plan](positive_lab/AGREEMENT.md) · [Fresh prompts and counts](positive_lab/AGREEMENT_DATA.md) · [Results and interventions at every depth](positive_lab/runs/agreement/README.md)

### Can explicit lessons improve agreement?

We used the 1,280 earlier prompts to teach the next verb in a separate copy of every model. We gave 18 pretrained models and 18 fresh controls the same 160 updates. The new exercise covered 24 other subject nouns and five other locations. Every group requires all four combinations, such as “The cat beside the boat”, “The cats beside the boat”, “The cat beside the boats” and “The cats beside the boats”. The words occurred in pretraining but were absent from the grammar lesson.

B solved every group in the lesson and 99.83% of groups with new locations and familiar subjects. It fell to 37.33% with new subjects alone. When both nouns changed, B rose from 0.28% before instruction to 24.44% afterward. Starting with random weights yielded 8.89% after instruction. Signed reached 49.72% after pretraining and instruction.

Familiar subjects were much easier. With only the short grammar lesson, B scored 84.50% and signed scored 100.00% on the new locations. Memorizing which verb goes with each first noun can explain this success.

The three B seeds solved 27, 31, 30 groups respectively out of 120 with both nouns new to the lesson. Each fell short of the required 60. Mean fourth-stage story loss rose from 4.322 to 18.145 nats per token for B. We preserved the original language checkpoints. [Grammar lesson and controls](positive_lab/runs/lesson_eval/README.md) · [Original plan](positive_lab/NUMBER_LESSONS.md) · [New words](positive_lab/NUMBER_TRANSFER_DATA.md)

## Would focusing the loss on the answers help?

In an exploratory continuation, we took each eight-layer checkpoint and replayed the same 24,576 existing training questions twice from the same starting weights. Each independent run used 1,024 updates. One scored all 958,054 positions. The other scored only the 94,349 answer tokens. These scores are on the previously inspected validation questions. They remain separate from the frozen test results.

Entries are mean exact matches on 3,088 questions. The last two columns require every answer in a matched group. A gain on individual answers can come from repeating a common label or learning the punctuation.

| Arm | Seeds | Before | Whole | Answer | Whole groups | Answer groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| signed | 3 | 8.50% | 10.00% | 12.20% | 0.53% | 1.94% |
| A | 3 | 2.02% | 2.71% | 3.80% | 0.00% | 0.35% |
| B | 3 | 3.13% | 4.08% | 5.36% | 0.00% | 0.18% |
| C | 3 | 3.38% | 4.23% | 5.76% | 0.18% | 0.18% |
| tied_B | 3 | 3.38% | 3.55% | 5.53% | 0.71% | 0.35% |
| tied_signed | 3 | 6.94% | 8.44% | 10.35% | 2.65% | 4.41% |

[Design](positive_lab/ANSWER_LOSS.md) · [Changes by seed and prose tradeoffs](positive_lab/runs/answer_loss/README.md)

[Removing and exchanging the evidence](positive_lab/runs/evidence_check/README.md)

### Additional checks

A separate 20-run test changed only the order of early copying lessons and two-owner examples. B passed once in five when simple examples came first and three times when the lessons were interleaved. The effect changed direction across seeds. [Copying curriculum analysis](positive_lab/runs/b_curriculum/README.md)

The new [matched social challenge](corpus_v1/social_challenge/README.md) contains 768 development and 1,536 reserved questions. Within each group the word and token counts are identical. Any classifier using counts alone is limited to 25% for the four statement types and 50% for belief location. The stories still state beliefs explicitly.

[Development social scores](positive_lab/runs/social_exam/growing64/dev/README.md)

[Reserved social scores](positive_lab/runs/social_exam/growing64/reserved/README.md)

[Context beyond the last token](positive_lab/runs/context_check/README.md)

[Context beyond four and eight tokens](positive_lab/runs/long_context/README.md)

**Reserved challenge.** Each model chooses among four labels or two locations. Whole-group scores require all four statements or all eight location queries right. Results are means over the three seeds.

| Model | Statements | Quartets | Locations | Groups of eight |
| --- | ---: | ---: | ---: | ---: |
| signed | 24.61% | 0.00% | 49.91% | 0.00% |
| A | 25.00% | 0.00% | 50.00% | 0.00% |
| B | 25.00% | 0.00% | 50.00% | 0.00% |
| C | 25.00% | 0.00% | 50.00% | 0.00% |

**Does the model use earlier words?** Keep the last input token, position, lesson, source and mode identical. Shuffle the next-token labels inside those groups. The table shows how much the original context reduced loss in nats per token on the same 189,920 validation targets throughout. Seed counts are in parentheses. A last-token-only control scores zero. Positive gains can arise from short phrases or punctuation alone.

| Model | 2 layers | 4 layers | 6 layers | 8 layers |
| --- | ---: | ---: | ---: | ---: |
| signed | +0.202 (3) | +0.502 (3) | +0.771 (3) | +0.952 (3) |
| A | +0.044 (3) | +0.135 (3) | +0.237 (3) | +0.280 (3) |
| B | +0.036 (3) | +0.107 (3) | +0.199 (3) | +0.252 (3) |
| C | +0.031 (3) | +0.133 (3) | +0.242 (3) | +0.265 (3) |

**What about earlier context at eight layers?** Repeat the same check holding the last four or eight input tokens identical. The groups cover different subsets of validation, 35.5% and 17.7% respectively. Compare models within a column. Many next tokens coincide by chance.

| Model | Seeds | 4 tokens fixed | 8 tokens fixed |
| --- | ---: | ---: | ---: |
| signed | 3 | +0.2856 | +0.1835 |
| A | 3 | +0.0466 | +0.0061 |
| B | 3 | +0.0461 | +0.0081 |
| C | 3 | +0.0410 | +0.0039 |

**Does tying carry over to next-token prediction?** These additional runs use the same curriculum, growth and early prediction losses. Numbers are mean stage-specific validation perplexities, with completed seeds in parentheses.

| Exploratory arm | 2 layers | 4 layers | 6 layers | 8 layers |
| --- | ---: | ---: | ---: | ---: |
| tied_B | 117.10 (3) | 86.08 (3) | 80.52 (3) | 91.83 (3) |
| tied_signed | 89.95 (3) | 59.30 (3) | 50.93 (3) | 64.40 (3) |

[Tied language trainer](positive_lab/tied_lm.py) · [Saved stages](positive_lab/runs/tied64/)

### A fully nonnegative substitute for a firing threshold

Nine additional runs replaced threshold subtraction with a smooth gate or a linear control. These models kept the initial weights and training schedule of the corresponding A or C run. Each saw all 10,001,748 tokens. We checked forward values on two validation batches at each of 36 checkpoints.

The **primary test failed**. Compared with threshold C, gated C changed fourth-lesson validation loss by +0.0014 nats per token on average. It improved in only one seed. In a secondary comparison, gated A reduced loss by 0.107 nats per token on average and improved in all three seeds.

Removing the feedforward gate entirely in C gave 83.75 perplexity across all validation lessons. This was numerically better than gated C at 86.26 and behind signed at 53.54. Attention and normalization remain nonlinear. These are validation results only. [Protocol](positive_lab/HILL.md) · [All results](positive_lab/runs/hill_eval/README.md)

[Does adjusting the confidence of the predictions close the perplexity gap?](positive_lab/runs/calibration/README.md)

### Do smaller attention updates and division help?

We trained nine more fully nonnegative models and reused the linear C and signed controls. The combined change reduced fourth-lesson validation loss in 1/3 seeds and increased mean loss by 0.07993 nats per token. It missed the planned target.

Reducing the attention update to one quarter on its own improved mean perplexity across all validation lessons from 83.75 to 81.80. Fourth-lesson loss still changed by +0.0201 nats per token. Division alone scored 99.59 perplexity and both changes together scored 90.35. The same validation tokens gave 69.73 for the previous-token baseline and 53.54 for signed. These follow-ups used previously examined validation data. [Plan](positive_lab/RESIDUAL.md) · [Full comparison](positive_lab/runs/residual_eval/README.md)

### Does the network add information to a count model?

Yes, on this validation split. We calibrated each predictor and selected a mixing weight on 128,931 tokens. All three tied B runs chose 40% neural predictions and 60% bigram predictions. On the remaining 127,903 validation tokens, all three mixtures beat both components in perplexity.

Mean perplexity was 79.46 for tied B alone, 56.58 for the calibrated bigram, 46.55 for the mixture and 27.73 for the signed mixture. Each mixture needs the training count table during prediction. This is a follow-up on validation data that we used earlier. [Fixed comparison](positive_lab/MIXTURE.md) · [Per-seed results](positive_lab/runs/mixture/README.md)

## Why dead units were only part of the problem

The old 6.3M-parameter Colab models had a structural failure. At the saved weights 3,825 of 4,096 A units and 6,819 of 10,240 C units could never reach their thresholds. Validation perplexity was 49.28 and 48.70, respectively. A smoothed previous-token predictor scored 47.48 and the signed model scored 15.82. The old data and tokenizer differ from this pilot.

In a separate implementation Gemini tested two-layer, roughly 437,000-parameter networks on 300,545 first-stage tokens with two seeds. In the first pass, stabilization restored activity but attention updates became extremely small. The values below are mean validation perplexities. The implementation uses a signed attention mask. Its B label refers to the divisive activation.

| Run | Signed | A raw | A stabilized | B | C raw | C stabilized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First pass | 71.42 | 142.35 | 107.61 | 107.15 | 188.62 | 109.24 |
| Revised pass | 71.42 | 142.35 | 102.77 | 101.39 | 188.62 | 103.47 |

[Original checkpoint audit](corpus_v1/checkpoint_audit.json) · [Prior baselines](corpus_v1/pilot_reference.json) · [Gemini first pass](positive_lab/runs/replication/first_pass.json) · [Gemini report](gemini_stability/REPORT.md)

## Local compute

The 12 primary runs, 27 controls and six tied variants received test scores. We scored another 18 models on validation only. The 63 runs used 630,110,124 training targets counting repetitions of the same corpus. Their 252 stage times add up to 7.12 hours. Several jobs ran at once. This sum excludes the smaller retrieval tasks, separate answer continuations and evaluation.

## What would justify scaling?

1. Repeat the retrieval result on unseen lengths, more than two people and natural questions. Keep all seeds and compare signed models with the same factor tying.
2. Balance the social tasks so the same words permit different answers. Test group accuracy, score original endings with people and withhold entire plots.
3. For each candidate concept, predict the direction of a small intervention in advance. Measure effects on related and unrelated examples against edits matched in magnitude.
4. Establish a language-quality and training-cost curve at several sizes before extrapolating to a billion parameters. The current data cannot price that run.

All new trials used local hardware. Electricity and subscription costs were not metered. The corpus remains local. Repeated evaluations share prompts, seeds are few and the retrieval variants reuse a development benchmark. [Run guide](positive_lab/OVERNIGHT.md) · [Source of this report](positive_lab/report.py)
