# Can a small language model learn in layers?

**Design memo · Curriculum v1 · 10,001,748 training tokens**

Give the model two facts about an apple and a pear. Ask who has each fruit. Swap the owners, keep the question fixed, and ask again. Then let the children exchange the fruit while a third person is away. Can the model distinguish where the apple is from where that person thinks it is?

This is the central test. We want to see which information the model uses, when it first becomes useful, and whether later training preserves it. Many questions have one-word answers, which makes the model's errors easy to inspect.

The [training preview](corpus_v1/PREVIEW.md), [audit](corpus_v1/audit.json), [coverage table](corpus_v1/coverage.tsv) and two development question sets describe the completed corpus. This memo preserves the original design. See the [morning report](MORNING_REPORT.md) for what ran, the [training controls](positive_lab/CONTROLS.md) for the actual schedules, and the [independent corpus review](positive_lab/corpus_review.md) for template shortcuts and limits on interpreting social reasoning.

## 1. What the four stages teach

Each stage adds a new demand while keeping earlier skills in play. The stage numbers express a proposed order of instruction. They carry no claim about the developmental age or school grade of a model.

| Stage | What changes | Examples from the build, shortened | Training records | Training targets |
|---|---|---|---:|---:|
| 1 | Identify things, people, letters and quantities | June kept the banana. Ada kept the plum. What did June keep? **banana** | 25,706 | 1,000,119 |
| 2 | Follow a reference or update a quantity | Ravi starts with 6 toys and gets 4 more. How many toys does Ravi end up with? **10** | 40,886 | 2,000,356 |
| 3 | Use the right person's evidence and connect events | Sofia put the toy car in a white bag. Zara moved it to a blue bag while Sofia was away. Nobody told Sofia. Where does Sofia think it is? **white bag** | 53,042 | 3,000,381 |
| 4 | Combine steps, infer intentions and write from a viewpoint | Mia buys 3 packs of 37 buttons each and gives away 45 buttons. How many buttons are left? **66** | 59,360 | 4,000,892 |

The [builder](curriculum/build.py) assigns each source a token budget. From stage 2 onward, about 75% of each source's training allocation goes to the current lesson and 25% to freshly generated earlier lessons. In stage 4, the four lesson levels contribute 241,701, 349,564, 409,031 and 3,000,596 tokens respectively. Each complete group can take the final count slightly over budget. Validation and test examples stay at the requested lesson level so that a score at stage 4 measures stage 4 material.

### The nine sources

The [manifest](corpus_v1/data/manifest.json) records the realized mixture, split counts and file hashes. Shares below are design targets by token count. The sources together supply 91 task labels.

| Source | Share | Training tokens | Purpose |
|---|---:|---:|---|
| [TinyStories passages](curriculum/stories.py) | 40% | 4,000,386 | Connected prose, dialogue and story endings |
| [Object lessons](curriculum/objects.py) | 12% | 1,200,199 | Properties, uses, consequences and changes of ownership |
| [Basic skills](curriculum/skills.py) | 8% | 800,102 | Spelling, counting, arithmetic, directions and ordered comparisons |
| [Reading and writing](curriculum/language.py) | 8% | 800,175 | Word senses, causes, emotions, retelling and original endings |
| [Social stories](curriculum/social.py) | 8% | 800,314 | Preference, permission, evidence, motives and claims |
| [Number system](curriculum/numbers.py) | 7% | 700,079 | Number names, place value, division, patterns, units and fractions |
| [English usage](curriculum/english.py) | 6% | 600,202 | Articles, plurals, quantity words and figurative language |
| [Matched pairs](curriculum/pairs.py) | 6% | 600,164 | Change a role and check whether the answer changes with it |
| [Speakers](curriculum/speakers.py) | 5% | 500,127 | Resolve “I”, “my”, “you” and “your” across turns and changes of mind |

The prose comes from a pinned sample of the synthetic [TinyStories V2 dataset](https://huggingface.co/datasets/roneneldan/TinyStories). The [fetch script](curriculum/fetch.sh) takes the first 64,000,000 bytes of the training file and 8,000,000 bytes of the validation file. It requires the pinned revision and the builder checks both source digests. The original validation sample is partitioned by source-row parity between validation and test.

The filter keeps complete source records of 70–205 words with balanced quotation marks, basic punctuation and ASCII text after cleanup. It removes selected terms and duplicate normalized openings of 18 words. Lessons 1 and 2 use sentence-complete openings of 28–56 and 52–86 words. Lessons 3 and 4 use full stories of 75–130 and 100–195 words. These are ranges for the lesson itself. Replay also brings short openings into later training stages. The 37,822 selected source stories each appear once across the three splits. The finite filter and the prefix sample limit the topics and styles represented.

### Language arts and maths

The curriculum moves from matching an answer in the passage to constructing one. One exercise asks whether the correct phrase is “how much jam” or “how many jam.” Another asks who “your” refers to when Maya tells Omar that he has his mask. Later, the model has to interpret “The lake is a mirror” as a description of reflection and distinguish a metaphor from a literal observation or an exaggeration.

For writing, keep the reader's point of view explicit. A child who saw a dog tap a box can describe the sound and the movement. Whether that child knows what is inside depends on earlier evidence. In the final stage, ask for a three-sentence story with a problem, a helpful act and a resolution. Score whether the ending follows from the setup and whether the perspective stays consistent. The supplied ending is one valid answer.

Maths begins with zero through twenty, spelling out numerals and counting visible objects. Place value distinguishes a digit from its value. In 62, the tens digit is 6 and its value is 60. Later exercises give an explicit sequence rule, distinguish sharing equally from filling fixed-size groups, simplify fractions such as 20/45 to 4/9, and convert 16 liters to 16,000 milliliters. The final two-step example above requires multiplying before subtracting.

The arithmetic generators use the same split function for unordered operand pairs. This keeps a reversed pair in the same split and checks intermediate pairs in multistep exercises. Number names and individual quantities recur. New wording and new pairs test limited forms of transfer. A separate test with unfamiliar operations would be needed to claim broader mathematical reasoning.

## 2. What one hundred familiar objects can tell us

The two editable tables cover 50 [home objects](curriculum/objects_home.tsv) and 50 [objects in the wider world](curriculum/objects_world.tsv). Each row contains the noun, category, part, use, place, action, immediate result and a related sentence. The [relation questions](curriculum/relations.tsv) give one independently worded question and answer per noun. When editing a row, read the action and result as a pair and check that the relation still supports its answer.

| Inventory | Examples |
|---|---|
| Food and kitchen | apple, egg, pancake, carrot, spoon, jar, whisk, rolling pin |
| Clothes, hygiene and rooms | mitten, coat, toothbrush, towel, pillow, drawer, basket |
| School and music | pencil, ruler, glue stick, drum, piano, flute, maraca |
| Play and travel | puppet, puzzle, kite, seesaw, bicycle, train, boat |
| Plants and outdoor work | sunflower, fern, vine, rake, watering can, wheelbarrow |

The generator asks 11 kinds of questions about each noun. The following trace uses the actual [balanced object questions](corpus_v1/object_diagnostics.jsonl). It shows why “knows apple” needs several scores.

| Ability | What the apple case tests | Expected response |
|---|---|---|
| Category | Classify the apple from the note | a fruit |
| Part | Identify the observed part | a core |
| Use | Say why someone picked the apple | make a snack |
| Place | Recall where it was found | in a fruit bowl |
| Find by use | Pick the snack card from the apple and wheelbarrow cards | apple |
| Relation | Identify the neighboring fruit | pear |
| Owner and use | Find who holds the snack card | Rosa |
| Cause | Identify what produced the bite mark | I take a bite of the apple |
| Effect | Predict a plausible immediate consequence of biting | A bite mark shows in the skin |
| Transfer | Follow the snack card through one swap | Eve |
| Perspective | Resolve “I” when Rosa replies to Eve | Rosa |

The [coverage table](corpus_v1/coverage.tsv) contains 23,204 training examples in this source. All 1,100 noun-by-question combinations occur, with 6–49 examples per combination. Apple is the focus in 247. The regular validation split covers 448 combinations across 99 nouns. The regular test split covers 434 across all 100 nouns. A single average over these sparse splits could hide entire missing question types for an individual object.

The [object diagnostic builder](curriculum/object_exam.py) fills that gap with one new prompt for each combination, yielding **1,100 extra prompts**. Each question type receives equal weight. There are 1,000 keyed responses and 100 possible-effect responses judged by rubric. The relation questions explicitly ask about another object. The training task called `object_link` asks about the person alongside the relation sentence. Track those separately. A single trial in a cell tells us where to look next, with limited precision for that cell.

### Repeat the apple probe

After each training stage, start a fresh context and use precisely the same unhinted prompt.

> Explain what an apple is.

Save the unedited completion, decoding settings and checkpoint. Give one point per supported feature for category, use, part, qualified property and a valid second meaning. A green apple is a useful check against an absolute claim about redness. Score the company sense separately because the training inventory teaches the fruit. Then present the fruit and company contexts from the [story questions](corpus_v1/diagnostics.jsonl) and repeat the ownership and swap checks. Keep the unhinted and prompted scores separate.

Use the same process for a few unrelated nouns, then check performance across the whole inventory. A model can produce a better definition while still losing track of the owner. The paired questions make that failure visible. Keep the earlier answers out of later prompts and out of training.

## 3. A story that separates observation, belief and motive

This passage is in the [developer-visible question set](curriculum/exam.py).

> Betty has a jar of sugar. Sam is her brother. Betty hides the jar in a box. Red is a little red dog. Red taps the box with his paw. Sam looks inside.

Ask six questions independently. Betty kept sugar. Betty hid the jar. The dog is red. The jar holds the sugar. The box holds the jar. Sam looked inside. Pay special attention to confusion between the jar and the box, and between the dog's name and its color. The story gives no reason for hiding the jar. A claim that Betty wanted to trick Sam would need more evidence.

A second exercise uses four independent scenes. In each, Sam asks for sugar and Betty says, “I have no sugar.”

| Evidence supplied before the same statement | Key | What the evidence supports |
|---|---|---|
| Betty used all the sugar and checked the empty jar | truth | Her report agrees with the state she observed |
| She saw the empty jar, then Dad filled it while she was out and nobody told her | mistake | Her information is out of date |
| She saw it full, wanted all the sugar and wanted Sam to believe there was none | lie | The story supplies knowledge and intent to mislead |
| The jar is full and Betty's evidence and belief are unspecified | unknown | The false claim alone leaves intent unresolved |

Follow up by asking for the actual state, what Betty believes, what she wants Sam to believe and what she says. These follow-ups are proposed checks. The existing four labels score the final classification. For the simple dog story, ask for Sam's first-person account ending before he opens the box. Score whether the answer stops at the right event and avoids granting him information he could not yet have.

A second control uses the same quantity twice. If Betty has three jars of sugar and Sam takes one, she has two jars left. The mass in grams is unknown. A model that always returns a number fails the second question. Similarly, preferring pears to apples leaves the person's opinion of apples open.

The [129 visible diagnostics](corpus_v1/diagnostics.jsonl) include 100 relation questions, six literal dog-story questions, four Betty judgments, four speaker questions, four apple probes, two familiar ownership questions, two unit checks, five negation, preference or permission checks and two writing prompts. Of those, 126 have keys and three use rubrics. Their longest prompt is 75 tokens. The words **Betty**, **Sam** and **sugar** are reserved across the corpus. The color red and the apple are intentionally familiar.

Both development sets are visible and share underlying facts. Together they offer 1,229 opportunities to inspect behavior. Use them for diagnosis and keep a new, independently authored set sealed for final claims. The shared relation sentences mean that the two sets cannot count as independent replications.

## 4. Three experiments that can be separated

A curriculum stage changes the examples offered to the model. An intermediate exit asks the model to predict from a particular block. Growth changes which trainable blocks exist. Treat each as a separate intervention.

| Experiment | Change one thing | Hold fixed | Evidence to look for |
|---|---|---|---|
| Curriculum | Present the four stages in order or globally shuffle the same records | Eight blocks, final output loss, optimizer schedule and token count | Earlier skills survive while later comparisons and story writing improve |
| Supervised exits | Add losses at blocks 2, 4 and 6 alongside the final block | Eight blocks, same example stream and final decoder | Intermediate predictions improve without unacceptable loss at the end |
| Growth | Begin with two blocks and add two at each stage boundary | Same ordered examples and evaluation points, final output loss | Comparable quality with fewer measured training resources |

[LayerSkip](https://arxiv.org/abs/2404.16710) trains intermediate predictions with a shared exit and progressively drops layers during training. For the first comparison, disable layer dropout in both arms to isolate intermediate supervision. Then measure the additional effect of dropout. Reading an intermediate state with the final decoder is a useful diagnostic even when that state never received a direct prediction loss. Label this distinction on every plot.

### Proposed growth schedule

These counts use the [pilot dimensions](pilot_configs.json) and [model definitions](experiments/models.py) with a 4,096-token vocabulary, context length 128, width 256 and four attention heads. The baseline feed-forward width is 512. The completely positive variant uses width 1,280 and factor rank 512. Here CP refers to the model's constrained matrix factors. A selected symmetric operator takes the form \(BB^\top\) with \(B\geq0\). The full causal network contains other operations.

| End of training stage | Cumulative targets | Blocks in growth arm | Conventional parameters | CP parameters |
|---|---:|---:|---:|---:|
| 1 | 1,000,119 | 2 | 3,180,805 | 3,182,341 |
| 2 | 3,000,475 | 4 | 4,231,433 | 4,234,505 |
| 3 | 6,000,856 | 6 | 5,282,061 | 5,286,669 |
| 4 | 10,001,748 | 8 | 6,332,689 | 6,338,833 |

For the growth arm, save weights and optimizer state before adding blocks. Preserve the tokenizer, embeddings, existing blocks, output head and optimizer history. Initialize new residual updates small, verify nonnegativity where required, and check that the new blocks receive gradients. Save outputs immediately before and after insertion on the same validation examples. This identifies a disruption caused by insertion itself. Allow earlier blocks to keep learning. Test freezing them in a separate comparison if retention remains a problem.

As a rough estimate of work, count one token passing through one block as one operation. Multiplying each stage's targets by its active depth gives 60,011,084 such operations across a pass, compared with 80,013,984 for eight blocks throughout. This approximate 25% reduction omits repeated context, padding, output projections, extra losses and hardware efficiency. Measure tokens per second, peak memory and total GPU time for the actual saving. Compare results both at matched targets and at matched compute.

## 5. What would justify a larger run?

### First check whether a model can connect two people to two objects

The [separate binding experiment](curriculum/binding.py) uses a 50-word vocabulary, 14-token prompts, 20 names and 25 nouns. Each pair swaps the two owners while keeping the noun positions and final query fixed. For example, “Ada kept the apple. Jo kept the pear. Item kept by Ada” calls for **apple**. Swap just the first two names and the answer becomes **pear**. The exact data format places spaces around the periods.

The generator produces 20,000 training rows, 2,000 validation rows and 2,000 test rows. Entire unordered noun pairs are held out, with 250 in training and 25 each in validation and test. Both candidate positions are balanced. A rule that always picks the first object gets half the individual answers right and zero complete pairs right. Score both members jointly, report accuracy across all vocabulary choices and then compare only the two candidate words. This separates choosing an object from generating its name.

Export this optional dataset with `.venv/bin/python -m curriculum.binding`. Keep its vocabulary, weights, prompts and performance tables separate from the larger curriculum. Further controls could introduce unfamiliar names, direct copying, an irrelevant third person and a changed sentence order. Those extensions need their own examples.

### What the earlier pilot established

The [archived fixed-depth pilot](RUN_STATUS.md) motivates this order. Its separate [frequency comparison](corpus_v1/pilot_reference.json) used a smaller training stream and its own tokenizer. The [checkpoint replay](corpus_v1/checkpoint_audit.json) found 318 distinct prompts among 483 evaluations. The semi-nonnegative model reached 15.14 validation perplexity and answered 54 of those 318 correctly. The conventional model reached 15.82 and answered 64 correctly. On that run the better next-token score coexisted with fewer correct answers. The replay also found all-zero value projections in blocks 2–8 of the strictly nonnegative model. Recheck this failure before interpreting the apparent specialization of quiet layers.

### Decide what counts as success before inspecting test answers

Use validation to choose settings. Record the baseline, seeds, acceptable quality loss and a minimum useful speed or selectivity gain before running the final comparison. The following protocol is proposed.

1. **Compare like with like.** Start with a conventional model and one positive variant. Cross architecture with supervised exits on and off. Use the same tokenizer, row order, training targets, tuning allowance and at least three paired seeds. Repeat the strongest comparison with curriculum order shuffled. Isolate growth last. The semi-nonnegative variant permits signed residuals and should have its own label.
2. **Measure language and answers separately.** Report held-out story loss, question-answer suffix loss, exact complete answers and the accuracy of whole contrast groups. Use the actual answer-token span and exclude the prompt from answer scoring. Report uncertainty by seed and by resampling intact groups. A correct single answer can come from guessing the first name.
3. **Track corrections and regressions.** For every checkpoint and available exit, re-run each earlier validation stage. Count wrong-to-right and right-to-wrong changes on the same prompts. Look at the hardest lesson separately. A shallow correct answer that becomes wrong at greater depth is as informative as a late correction.
4. **Test causal selectivity.** Choose candidate units on a calibration subset by their response to apple examples across varied contexts. On held-out examples, silence them and measure the increase in correct-answer loss for apples, comparable fruits and unrelated stories. Repeat with equal-sized random sets matched by layer and firing frequency, and with the same intervention on a second noun. A selective effect should exceed the random controls while sparing unrelated answers. Replicate with shifted wording and swapped roles.
5. **Check model health.** Log negative weight and state counts, activation rates, units that never fire, residual update size, attention value norms and gradient norms by layer. Compare an untouched run with a block bypass. Near-zero changes after bypass can reflect an inactive block. A single sparsity statistic cannot establish interpretability.
6. **Review prose blind.** Hide model identity and randomize the order of completions. Score factual consistency, perspective, causal continuity, adherence to the requested form and original wording separately. Keep representative failures alongside high-scoring examples.

The generated splits contain **8,459 matched pairs** and **431 four-scene groups** across training, validation and test combined. The training partition contains 8,083 pairs and 416 four-scene groups. The test partition contains 195 pairs and only seven complete four-scene groups. Publish group counts alongside accuracy. Additional unseen scenes are important before drawing conclusions about motives.

A reliable effect on these exercises would support a larger pilot using more varied text. The data alone cannot establish human-like development, a separable reasoning core, a speedup in serving, or parity with a general-purpose language model.

## 6. Reproduce and inspect the build

Run from `positive-nn-experiments/`. The recorded environment used CPython 3.12.13 and uv 0.11.2. Use the first command in a fresh checkout. If the project already has a compatible virtual environment, keep it and begin with the dependency check. The [requirements](curriculum/requirements.txt) pin NumPy and Tokenizers. The build runs on CPU and the fetch step requires network access.

```sh
uv venv --no-cache --system-certs --python 3.12.13 .venv
uv pip install --no-cache --system-certs --python .venv/bin/python -r curriculum/requirements.txt
sh curriculum/fetch.sh
.venv/bin/python -m curriculum.build
.venv/bin/python -m curriculum.verify
.venv/bin/python -m curriculum.object_exam
.venv/bin/python -m curriculum.loader
.venv/bin/python -m unittest discover -s curriculum -t . -q
```

The builder replaces generated data files, and the verification commands regenerate the reports and diagnostics. Preserve a copy before changing seeds or templates. The generated directory is ignored by Git. The commands above recreate the corpus and both development sets. The optional historical pilot reports require the separate archived experiment files.

| Split | Examples | Supervised targets | Language passages | Keyed answers | Writing references |
|---|---:|---:|---:|---:|---:|
| Training | 178,994 | 10,001,748 | 35,870 | 134,890 | 8,234 |
| Validation | 4,225 | 256,834 | 979 | 3,088 | 158 |
| Test | 4,227 | 257,515 | 973 | 3,086 | 168 |

The recorded run used seed `1407`. Its manifest SHA-256 is `9347769d9138870a98943a8de08c7f8c17afc842cb030b6cab41c5d63c4ac37b`. The [verifier](curriculum/verify.py) checked two source digests and 25 generated files, covering 12 JSONL parts, 12 binary parts and the tokenizer. It re-encoded every record, checked offsets, lengths and selected answer rules, and found 187,446 unique normalized prompts. Normalization keeps lowercase letters and digits as words. Paraphrases, repeated facts, role cues and similar plots can still cross partitions.

**Loading the data.** The byte-level BPE vocabulary is fitted on training-source prose and generated stage-one material. Reuse the saved [tokenizer](corpus_v1/data/tokenizer.json) across all arms and start new model weights. Even another vocabulary of the same size can assign different IDs to the same string. Each JSONL row carries lesson, task, structured facts, prompt components, the rendered text, token count and offset. Only the rendered text and record boundaries feed the model. Keep the answers and metadata out of evaluation inputs.

The [loader](curriculum/loader.py) reads little-endian unsigned 16-bit IDs from each matching binary file. A record ends with token 3. It starts the shifted input with token 2. Question-answer and writing records fit one 128-token window. Longer prose can reach 256 tokens. Overlapping windows provide context, and repeated targets and right padding receive the ignore label `-100`. The loader scores every original token once, including the end marker. It trains on the prompt as well as the answer. A trainer that slices the concatenated stream at fixed offsets can lose a question just before its answer.

The loader replay matched the three target totals above in order. The first 24 curriculum tests passed, including the binding and layout tests. Before a new experiment, manually read a stratified sample from each stage and each response mode. Check ambiguous references, alternative valid answers, repeated sentence frames and whether a question can be answered after hiding the story. These checks address the central risk in this curriculum. A model can learn the language of the question and still miss what changed in the story.
