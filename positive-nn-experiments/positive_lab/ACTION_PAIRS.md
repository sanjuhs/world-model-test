# Can a model use both the name and the action?

One person handles two objects in each repeated-actor story. The two queries
below share the same facts and the same final name. Only the action changes.

    Max picked up the toy . Jo picked up the key . Jo put away the apple . Max put away the shell .
    item picked up by Jo    -> key
    item put away by Jo     -> apple

A deterministic predictor receiving only the facts and the final name must
return the same output twice. Its accuracy is at most 50% across these paired
queries, and it cannot solve a complete repeated-actor scene. A contextual
representation of the final name can carry information about the action.

## Using the data

[The generator](../curriculum/action_pairs.py) is pure Python. A row is a
tuple of fact IDs, a separate tuple of question IDs and one integer answer.
Every fact ends with a whitespace-separated period. The longest fact stream
has 24 tokens in training and 36 in evaluation. The longest query has six.

```python
from curriculum import action_pairs as d

facts, query, answer = next(d.training(seed=181, repeated=True))
print(d.decode(facts), d.decode(query), d.VOCAB[answer])
rows = d.cases(split='val')['novel4']
novel_indices = [i for i, (_, q, _) in enumerate(rows) if d.heldout_pair(q[-1], q)]
for i, j in d.verb_pairs(rows):
    assert rows[i][0] == rows[j][0]
    assert rows[i][1][-1] == rows[j][1][-1]
    assert rows[i][2] != rows[j][2]
```

The 62 IDs are exactly those of [scope_data](SCOPE_DATA.md). The four
actions are “held”, “lifted”, “picked up” and “put away”. The simple
grammar uses 55 IDs in both training and evaluation. Seven inherited tokens
are unused. All output IDs can remain available for prediction.

## Matched training streams

Use the same seed for `repeated=True` and `repeated=False`. Scenes begin
as two people crossed with two actions, one object per combination. All
four objects are distinct. For the unique-actor control, two disjoint
grids exchange actors on the action that the query does not ask about.
This yields four different people per scene. Objects, actions, clause
positions, questions, answers and prompt lengths match exactly row by row.

Each stream has 69,120 unique assignments and 1,831,680 input tokens.
The schedule covers all six action pairs and all 24 clause orders.
Each ordered actor–action layout asks about every position equally often
with independently assigned objects. Each allowed actor–action combination
occurs 4,608 times and is queried 1,152 times in each stream.

## What is held out?

Each of the 20 names has exactly one forbidden action. Five names are
assigned to each action by seed 440163. Neither training stream contains
any forbidden combination, even in distractor clauses. Actors are sampled
from people allowed to perform both actions. In the novel cases exactly
one fact per scene breaks that rule. Each name supplies the forbidden
combination in 20 of the 400 scenes in each such case.

A separate object ring with seed 619202 reserves 25 unordered pairs for
validation and another 25 for test. The remaining 250 pairs are eligible
for training. Every evaluation scene contains one pair from its own
reserved split and no other reserved pair. Each appears in 16 scenes per
case. The new reserved pairs are disjoint from the earlier scope suite's
reserved pairs. Start from fresh weights because the training partitions
of the two suites differ.

## Scoring

Each case has 400 scenes. Consecutive blocks of `2*d.COUNTS[case]` rows
ask about every fact in its original order, then repeat those questions
in the same order after reversing the facts. Preserve the row order when
batching. The four-fact cases use the same objects, actions and order.

| Case | Facts | Prompts | Contrast |
|---|---:|---:|---|
| unique4 | 4 | 3,200 | Four different people with familiar actions |
| familiar4 | 4 | 3,200 | Two people with two familiar actions each |
| novel4 | 4 | 3,200 | Replace one familiar actor in both clauses to create one forbidden combination |
| rephrase4 | 4 | 3,200 | Prepend “the” to every novel4 query |
| novel6 | 6 | 4,800 | Three people crossed with two actions, one forbidden combination |

Report the fraction of scenes solved in full and per-question accuracy.
In each novel case only 800 questions ask directly about the forbidden
combination. Report those separately using `heldout_pair(q[-1], q)`.
The other questions in those scenes still contain the novel fact in
their context. Use `familiar4` as a control with only familiar facts.

`verb_pairs(rows)` yields two indices in the same fact ordering for one
person. If one combination is forbidden, its index comes first. Count a
pair as solved only when both answers are correct. There are 1,600 pairs
per repeated four-fact case and 2,400 in the six-fact case. The unique
case has none. Rephrasing changes length as well as wording, and six facts
increase both the number of people and the prompt length. These controlled
exercises test retrieval under the stated grammar.

Run `.venv/bin/python -B -m unittest curriculum.test_action_pairs -v` from
the repository root. [The checks](../curriculum/test_action_pairs.py) read
both full training streams at seed 181 and both generated evaluation splits
without loading any model or previous benchmark examples.
