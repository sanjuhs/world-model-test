# Can a model combine a person and an action?

The nonnegative memory using all question words and repeated actors solved **100.00%** of complete novel scenes at the median. It reached 90% on 5/5 seeds. The same architecture trained with one item per actor scored 100.00%. The median paired change was +0.00 points, with 0/5 seeds improving.

Every four-fact challenge scene asks about two people performing two actions. One of the four person-action combinations never occurs in training. The correct answer comes from a full 62-word vocabulary. A complete scene requires four correct answers in both orders. Every model trains from scratch with an explicit story and question field. The whole-question memory adds up the word vectors, so it has no notion of word order inside the question.

## Main comparison

| Seed | Unique actors, scenes | Repeated actors, scenes | Change in points | Repeated, held pair correct |
|---|---:|---:|---:|---:|
| 461 | 400/400 | 400/400 | +0.00 | 800/800 |
| 479 | 400/400 | 400/400 | +0.00 | 800/800 |
| 491 | 400/400 | 400/400 | +0.00 | 800/800 |
| 503 | 400/400 | 400/400 | +0.00 | 800/800 |
| 521 | 400/400 | 400/400 | +0.00 | 800/800 |

## Other conditions

All rates are five-seed medians. Each condition uses 400 scenes. Unique tests four different people. Familiar repeats two people with familiar combinations. Novel holds out a combination. Rephrased inserts “the” in those questions. Six facts tests three people and two actions, requiring twelve correct answers per scene.

| Vectors | Query | Training | Unique | Familiar | Novel | Rephrased | Six facts | Individual, novel |
|---|---|---|---:|---:|---:|---:|---:|---:|
| positive | whole | repeated | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| positive | whole | unique | 100.00% | 100.00% | 100.00% | 99.50% | 100.00% | 100.00% |
| positive | final | repeated | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 50.00% |
| positive | final | unique | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 50.00% |
| signed | whole | repeated | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| signed | whole | unique | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| signed | final | repeated | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 50.00% |
| signed | final | unique | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 50.00% |

Keeping the same person and story but changing the verb switched the positive repeated-actor model’s prediction on 100.00% of the 1,600 paired questions. It answered both versions correctly on 100.00% of pairs. Both figures are medians over seeds.

## First held-out scene

> Zara picked up the ball. Ada picked up the banana. Zara held the bell. Ada held the plum.

| Question | Answer | Predicted, seed 461 | New pair |
|---|---|---|---|
| item picked up by Zara | ball | ball | yes |
| item picked up by Ada | banana | banana | no |
| item held by Zara | bell | bell | no |
| item held by Ada | plum | plum | no |

## Interpretation

Before training, the positive whole-question model solved a median of 0/400 novel scenes. After training, leaving out the actor or keeping only the actor gave zero complete novel scenes in every whole-question run. Each edit makes two different targets share the same input representation. The result follows from the task and architecture.

This is a controlled test of associative lookup. A bag of question words is enough to solve it. All words are familiar, each sentence describes one event, and the network receives the question boundary. There is no demonstration of general reasoning, independent concept neurons or open-ended generation.

[Plan](../../COMPOSE.md) · [Data design](../../ACTION_PAIRS.md) · [Code](../../compose.py) · [Scores and hashes](summary.json)
