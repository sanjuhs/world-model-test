# How much of the story must an item see?

[scope_data.py](../curriculum/scope_data.py) generates simple owner retrieval
problems for comparing attention to all earlier words, the previous six tokens
or the words in the current sentence. The first layer may associate each noun
with an earlier name. The second layer can retrieve that association when
the query ends in a name. The probes below test predictions of this account.

## Data interface

```python
from curriculum import scope_data as d

x, y = next(d.training(seed=181))
print(d.decode(x), d.VOCAB[y])
validation = d.cases(split='val')
for case, rows in validation.items():
    n = d.OWNERS[case]
    for start in range(0, len(rows), 2*n):
        group = rows[start:start+2*n]
```

Each sample contains the input ID tuple and one answer ID. No metadata, answer
choices or special markers enter the prompt. The last token is the queried
name. Keep that position for the output when using right padding. Exclude
padding from token counts and calibration. Restore the original row order
before grouping. `MAX_LENGTH` is a shared capacity of 35 positions. The
longest training row has 27 tokens and the longest evaluation row has 31.

The 62 words preserve the [earlier vocabulary](VARIED_DATA.md) and append
`and` as ID 61. Names occupy 0–19 and objects 20–44. All words appear
in training. Score over the full vocabulary.

## Training and separation

The seed controls a shuffled stream of 99,900 distinct assignments with
2,097,576 input tokens. The generator uses a fresh random stream and a new
noun ring, seed 114085. Among the 300 unordered noun pairs, 250 belong to
training, 25 to validation and 25 to test. The last two sets are disjoint
from both prior varied_owners holdouts. They can occur in the previous
suite's training data, so use freshly initialized models for this study.

Training uses only training pairs. Within each story the owner-to-noun gaps
have at least two different lengths. Gap means noun index minus name index.
For every queried position and training question, each of the six two-owner
layouts occurs 1,389 times and each of the 24 three-owner layouts occurs
231 times. This gives 50,004 two-owner and 49,896 three-owner prompts.

| Family | Gap 3 | Gap 4 | Gap 5 |
|---|---|---|---|
| 1 | held | picked up | carefully picked up |
| 2 | lifted | put away | gently put away |
| 3 | held | gently lifted | lifted and held |

Training questions end in the name, preceded by “the item handled by”,
“find the item handled by” or “show me the item handled by”.

## Matched probes

`cases(split='test')` returns nine lists, with 25,200 prompts per split.
Each case uses 450 scenes. Each scene contains exactly one pair reserved
for that split, with 18 scenes per reserved pair. The other pairs all
belong to training. Consecutive groups of `2*n` rows query every owner
in original order, then repeat those queries with the facts reversed.
Report both per-query accuracy and the fraction of scenes answered
completely. All three-owner cases start with the same underlying scenes.

| Case | Change from the three-owner primary probe |
|---|---|
| brief3 | Primary probe with the unseen four-token question “item handled by NAME” |
| full3 | Familiar six-token question “find the item handled by NAME” |
| alternate3 | Unseen six-token question “show the item handled by NAME” |
| brief4 | Four owners in separately sampled scenes with the same brief question |
| gap6 | Every owner “lifted and put away the NOUN” |
| gap7 | Every owner “gently lifted and put away the NOUN” |
| gap7_alt | Every owner “picked up and put away the NOUN” |
| joined3 | Replace the period between original owners 0 and 1 with “and” in both orders |
| swap3 | Exchange only the names in original clauses 0 and 1 and recompute answers |

For `swap3`, compare with `brief3` row by row. Questions, noun positions
and verbs remain fixed. The correct answer changes for rows 0, 1, 3 and 4
in each group of six. Rows 2 and 5 test whether an unrelated answer stays
stable. Check whether **both** predictions in each matched pair are correct.
Changing guesses alone does not establish that the model followed the swap.

For a six-token attention window, an item at gap 6 can directly see its
owner while an item at gap 7 cannot. The exact difference between `gap6`
and `gap7` is one “gently” per fact. Compare that change across model
conditions and check `gap7_alt` for sensitivity to wording. All three
long-gap cases have uniform lengths and new verb phrases. They also change
distances to the final query. A lower score alone cannot identify the
attention mechanism. The `joined3` probe preserves every position while
changing one sentence boundary and one lexical token.

Run `.venv/bin/python -B -m unittest curriculum.test_scope_data -v`
from the repository root for the [five checks](../curriculum/test_scope_data.py).
They cover the full training stream at seed 181, both generated evaluation
splits, partition membership, word coverage, role balance, order and exact
paired interventions. The generator and checks use no model checkpoints.
