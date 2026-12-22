# What the first curriculum can measure

**Keep v1 as a language and retrieval pilot. Replace the social reasoning exam before drawing conclusions about beliefs or lying.** Two rules that ignore the question solved every validation example in their respective task families. The experiment also gives relatively little direct practice answering questions despite its ten million tokens.

## Two ways to get perfect scores

| Development task | Rule applied to the passage alone | Correct rows | Entire groups correct |
|---|---|---:|---:|
| Statement classification | Count occurrences of each distinct color and sort the counts. Look up the training majority for that signature. | 51/51 | 8/8 quartets |
| Believed location | Split on spaces. Return word 9 if words 1 and 11 match, otherwise word 21. Positions start at 1. | 54/54 | 27/27 pairs |

The statement signatures were pure in training. Four identical color mentions always meant truth (648 examples), 1+3 meant mistake (643), 2+2 meant lie (642), and 1+2 meant unknown (658). In the validation quartet beginning with `60a030fa`, Amos makes the same claim about a flag in a purple bin each time. Naming a green location twice rather than once changes the label. The lookup needs neither the speaker nor the order of events. The 51 examples include 19 outside the quartets.

In `db2ccae7`, “Cody and Ken saw the tomato in the yellow box. Ken left the room.” Cody later moves it to the white box. The question always targets the first person mentioned. The word-position rule even gets all 3,104 training rows right.

These are exploratory checks designed after inspecting the templates. Each rule is given the task family. They demonstrate a sufficient shortcut. They do not establish what any checkpoint learned.

**Next experiment.** Give the same bag of words different correct answers. Vary the queried person and the order of clauses. Balance names and locations across roles. Include an explicit alternate belief and evidence whose owner matters. Score exact responses, individual option choices, and success on all members of the same scene separately. Report the bag-of-words and fixed-position rules alongside model scores.

## How much answer practice is there?

| Stage | Training tokens | Short QA rows | Short answer tokens | Share | Writing rows | Story rows |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1,000,119 | 19,426 | 68,195 | 6.82% | 0 | 6,280 |
| 2 | 2,000,356 | 31,355 | 107,212 | 5.36% | 500 | 9,031 |
| 3 | 3,000,381 | 40,646 | 174,995 | 5.83% | 2,531 | 9,865 |
| 4 | 4,000,892 | 43,463 | 178,902 | 4.47% | 5,203 | 10,694 |

Short answers account for **529,304 of 10,001,748 training targets (5.29%)**. Writing answers contribute a further 135,358 (1.35%). Both include punctuation and the end token, verified against the saved binary records. These shares describe token exposure. The gradients can have different magnitudes. The answers already appear as contiguous words in the passage for 70,965 of 134,890 short training questions (52.6%). Copying is valuable here, but choosing the right person or object is a separate skill.

At fixed tokens, compare the current next-token loss with a run that increases the weight of answer tokens. Keep identical examples, order and checkpoints. Track passage loss and free answers separately to catch any decline in story quality.

## Repetition, transfer and originality

| Validation mode | Rows | Same normalized prompt in training | At least 10 consecutive words shared | Same answer seen in that training task |
|---|---:|---:|---:|---:|
| Story or passage | 979 | 0 | 754 (77.0%) | — |
| Short QA | 3,088 | 0 | 828 (26.8%) | 2,290 (74.2%) |
| Writing | 158 | 0 | 60 (38.0%) | — |

The overlap check lowercases and splits context plus question into alphanumeric words. It excludes answers. A common opening is enough for a match. Familiar phrasing alone cannot establish leakage. For example, 23,404 of 35,870 training passages begin with “Once upon a time”. Among short validation questions, 269 repeat a question verbatim after normalization. No validation context matched a complete normalized training context.

All 362 paired validation answers recur in their training task. For speaker questions that number is 158/274, and for figurative meanings it is 9/27. Unseen answer strings can be copied or assembled from familiar tokens. Report results separately for familiar and novel targets before interpreting a large task difference.

The 1,059 training examples for `creative_story` reduce to **12 plots** when keyed by problem, help and outcome. All 23 validation stories use one of those plots. In `91072be2` a missing drum is replaced by an empty tin. Changing names or setting leaves the same solution. Hold out entire plots, request two different endings, and score whether each preserves the setup and offers a distinct coherent solution. A single reference string cannot measure originality.

## What the stratified reading found

The sample covers all nine sources, all three response modes and all four stages. IDs below are prefixes of the stored record IDs. Additional targeted examples helped check issues raised by the sample.

| Source | Evidence and interpretation |
|---|---|
| Paired | In `61564f6d`, “June kept the banana. Ada kept the plum.” Asking about June is clear. Also ask about Ada without changing the story to test whether the query controls the answer. |
| Skills | `9152966b` starts with 15 drums and gives away 3. The label 12 is consistent. Recomputing addition, subtraction, multiplication, multistep arithmetic and number patterns from visible text found zero mismatches across 10,016 training and 199 validation rows. |
| Numbers | `e31a0c7c` asks for 14/15 of 555 stamps, correctly giving 518. Keep fractional arithmetic separate from language comprehension in the scorecard. |
| English | `36f1e3cf` asks “How ___ jugs of milk do we have?” The label “many” correctly follows the unit. Try matched questions removing “jugs of” to test a change to “much”. |
| Speakers | `534ee21d` uses “I brought your flute” and a reversed reply about a hat. The owner is the addressee. This tests pronoun resolution under explicit turns. |
| Objects | `32417cb5` states “The fern is a leafy plant” and asks for its kind. Compare the same question with and without that sentence to separate extraction from recall. |
| Social | `f93ef696` states that Yuri likes beans and asks whether Yuri dislikes them. “No” assumes the attitudes are mutually exclusive. Make that convention explicit or allow mixed preferences. This task provides no evidence of a model refusing a request. |
| Language | `fa68f3ee` says “Anya left their carrot at the cottage.” A question about ownership requires more than leaving something somewhere. In `4b3ba5cf` “Keep the first sentence and invent a new ending” leaves the output format unclear. All 20 validation references omit the first sentence. Specify “Write only the new ending.” |
| TinyStories | `31e5256a` ends a stage-2 excerpt after a girl is abducted, without a resolution. `2ca275f9` contains “the bunnies nose”. Review early excerpts for disturbing themes, unfinished events and grammar. Length and keyword filters alone missed these cases. |

## Reproduce the review

Run from the experiment root on one CPU. Neither command reads the test split or changes the corpus.

```sh
.venv/bin/python -m positive_lab.corpus_review
.venv/bin/python -m positive_lab.corpus_review --sample
```

The full scan covers 178,994 training and 4,225 validation records including replay. For the qualitative reading, take the first current-lesson record in the stored shuffled order for every populated split × stage × source × mode cell. This yields 80 examples, with 9, 10, 11 and 10 per stage in each split. The reading identifies failure modes. It does not estimate their population frequency.
