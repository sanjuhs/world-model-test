# What a fully nonnegative network learned

22 Dec 2026, 09:46 AM IST · 63 full-corpus runs on local CPUs · 45 with test scores and 18 validation-only follow-ups · $0 in new GPU rentals

**A fully nonnegative network learned who kept what.** The nonnegative language models still trailed a simple previous-token predictor. Continue the small interpretability study and defer a billion-parameter run.

**[Inspect all eight layers](LAYER_EXPLORER.html)** · Open model B offline. Switch between “bird” and “birds”, silence a unit and compare predictions before and after the grammar lesson.

**[Redirect a name](NAME_EXPLORER.html)** · **[Inspect a word](WORD_EXPLORER.html)** · These two demos use the smaller word memory.

## The owner test

A and B each passed 2/5 runs. C and the signed control passed 5/5. Combining B’s competition with C’s shared weights gave **tied B**. This fully nonnegative 41,720-parameter model passed 5/5 on the same [fixed task](positive_lab/runs/tied_primary/README.md). Median accuracy was **99.9%** on 1,000 owner swaps, requiring both answers right.

Swapping attention between items made tied B choose the other object [99.84% of the time](positive_lab/runs/tied_mechanism/README.md), versus 26.80% for equal attention diverted elsewhere. On a [four-question check](positive_lab/runs/tied_primary/README.md), dropping “kept” took every run to zero complete stories. Restoring relative distances recovered 99.95% at the median.

## Can we isolate a word?

A specialized **9,052-parameter memory** solved [450/450 scenes](positive_lab/runs/scope/README.md) across five runs, including all twelve answers before and after name swaps. It expects the name last. Signed and unrestricted controls also solved the original scenes. [Two items per person](positive_lab/runs/action/README.md) broke this approach. A [new memory](positive_lab/runs/compose/README.md) that summed question words solved the harder task on a separate dataset.

Silencing [four of 48 values](positive_lab/runs/word_units/README.md) showed no repeatable selectivity. With eight values and matched dense starts, [9 of 25 nouns](positive_lab/runs/init_control/README.md) showed selective recall loss in at least four of five nonnegative runs, versus **0 of 25** for signed. The edits removed much more target signal than control edits. This suggests concentrated word codes. Dedicated concept neurons remain unproven.

**Can we redirect the answer?** Adding eight values from another person’s learned name vector made the memory follow that person’s item on **96.92%** of story pairs, versus 3.76% after rotating those values. Signed models reached 94.44%. The edit supplied a name, never an item. [Paired steering test](positive_lab/runs/owner_steering/README.md)

## Learning from the full corpus

Models grew from 2 to 8 layers and 590,337 to 788,481 parameters. A and C subtract a threshold. B keeps the forward pass nonnegative. Gradients can have either sign.

Held-out test across all stages. Exact match covers 3,086 questions. Lower perplexity is better. Rows average runs.

| Model | Seeds | Perplexity | Exact | Whole groups |
| --- | ---: | ---: | ---: | ---: |
| Signed | 3 | 44.54 | 13.52% | 3.30% |
| A · threshold | 3 | 100.90 | 3.08% | 0.17% |
| B · competition | 3 | 123.94 | 4.27% | 0.00% |
| C · tied threshold | 3 | 76.22 | 4.87% | 0.00% |

The previous-token baseline scored 62.07 perplexity on 257,515 test tokens, ahead of A, B and C. Tied B scored 85.47. [Per-seed results](positive_lab/runs/final_exam/README.md)

A baseline given the task name scored 10.17% by guessing its most frequent answer. The 202 groups require all related answers to be right. [By task](positive_lab/runs/qa_exam/test/README.md)

**Activity.** Across A, B and C, 13,824 of 13,824 feedforward units exceeded 0.000001 at least once on fourth-stage validation. B can stay active by construction.

**Layer growth helped B and C** on fourth-lesson validation across all three seeds. Adding early predictions also helped C consistently. Shuffling lessons improved pooled test perplexity for all nine comparisons, including B from 123.94 to 88.61. [Matched controls](positive_lab/runs/control_audit/README.md)

**Can we read a category?** For 64 familiar nouns, an external classifier identified the category from B’s embeddings with 38.5% accuracy. Four tokens later at layer eight, it scored 15.6%. Chance was 12.5% and lesson frequencies alone gave 29.7%. [All layers and seeds](positive_lab/runs/noun_probe/README.md)

**A separate grammar lesson exposed a limit.** B chose “is” or “are” correctly on 99.83% of four-sentence groups with familiar subjects in new places. With both nouns new to the lesson, B scored 24.44%, versus 49.72% for signed. Story prediction worsened sharply. [Grammar lesson and controls](positive_lab/runs/lesson_eval/README.md)

None of the 12 primary models solved a full group on the balanced [belief and deception test](positive_lab/runs/social_exam/growing64/reserved/README.md).

## A sample from the corpus

> June kept the banana. Ada kept the plum. What did June keep? **banana**

The 178,994 training examples contain **10,001,748 tokens**, about 40% from TinyStories and 60% from generated exercises. Only 5.29% of the targets were short answers. All 25 data hashes passed.

[Actual lessons](corpus_v1/PREVIEW.md) · [Design and corpus](CURRICULUM.md) · [Data audit](positive_lab/corpus_review.md) · [New challenge](corpus_v1/social_challenge/README.md)

**[Detailed findings](EXPERIMENT_NOTES.md)** · [Combining counts and neural predictions](positive_lab/runs/mixture/README.md) · [Reproduction guide](positive_lab/OVERNIGHT.md) · [Gemini comparison](gemini_stability/REPORT.md)

All training ran locally. Electricity and subscription costs were not measured.
