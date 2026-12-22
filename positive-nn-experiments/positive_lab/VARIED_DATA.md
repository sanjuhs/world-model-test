# Does variable spacing between facts help owner retrieval?

The two training streams ask about the same people and objects in the same
order. Only the clause templates change. In one stream every fact in a story
uses the same template. In the other, each story contains at least two different
clause lengths. Both streams already vary length **between** stories.

Here is a matched pair from seed 843. The answer to both is `orange`.

    Nina picked up the cup . Rose picked up the orange . find the item handled by Rose
    Nina held the cup . Rose picked up the orange . find the item handled by Rose

## Using the data

From the repository root, the [generator](../curriculum/varied_owners.py)
needs only the Python standard library and the name and noun lists in binding.py.

```python
from curriculum import varied_owners as d

same = d.training(181, mixed=False)
mixed = d.training(181, mixed=True)
for (x0, y0), (x1, y1) in zip(same, mixed, strict=True):
    assert x0[-1] == x1[-1] and y0 == y1
    # Batch the inputs and targets separately for each training condition.

validation = d.heldout(3, mixed=True, split='val')
for x, y in validation['full'][:6]:
    print(d.decode(x), '->', d.VOCAB[y])
```

Each row is a tuple of input IDs and one integer answer ID. The 61-word
vocabulary includes 20 names at IDs 0–19 and 25 objects at IDs 20–44.
All words occur in training. The model receives only the prompt. The last
token is always the queried name. Score over all 61 words. There is no
dedicated pad token. With causal attention, right-pad to the batch maximum
and take the output at each true last token. Exclude padding from losses,
calibration and token counts. If sorting by length, restore the evaluation
order before grouping. Keep the same example indices in corresponding
training batches so length sorting does not also change the assignments.

## What changes

Each fact has the form `NAME ACTION the NOUN .`. The noun is three, four or
five token positions after its owner. All actions involve handling the item.

| Family | 5 tokens | 6 tokens | 7 tokens |
|---|---|---|---|
| 1 | held | picked up | carefully picked up |
| 2 | lifted | put away | gently put away |

A story uses one family. With mixed lengths, every nonconstant ordered tuple
of lengths appears equally often within each owner count, question and target
position. There are six layouts for two owners and 24 for three. Rotating all
length choices modulo three gives equal frequencies at every position. The
uniform stream repeats the template of one designated clause across the story.
The designated position rotates across training blocks.

| Owners | Examples | Per frame | Per frame and target position | Mean input tokens |
|---:|---:|---:|---:|---:|
| 2 | 50,004 | 16,668 | 8,334 | 18 |
| 3 | 49,896 | 16,632 | 5,544 | 24 |

Each stream has **99,900 distinct assignments and 2,097,576 input tokens**.
The counts of each word and template agree exactly between streams. The
template margins also match within each owner count, question, target position
and clause position. Individual lengths and padded compute can differ. The
maximum prompt length is 28 in training and 35 across evaluation sets.

| Key | Question ending | Tokens | Use |
|---|---|---:|---|
| short | the item handled by NAME | 5 | Train and evaluate |
| full | find the item handled by NAME | 6 | Train and evaluate |
| long | show me the item handled by NAME | 7 | Train and evaluate |
| alternate | show the item handled by NAME | 6 | New wording at a familiar length |
| brief | item handled by NAME | 4 | Shorter than training |

## Partition and scoring

A fresh ring of the 25 nouns uses seed 81623. Of the 300 unordered pairs,
ring distances 1–10 define 250 training pairs, distance 11 defines 25
validation pairs, and distance 12 defines 25 test pairs. Each noun has 20
training neighbors and two in each held-out split. Every training pair in
a story belongs to the training partition. Each held-out story contains
exactly one reserved pair from its split, with all remaining pairs in training.
Assignment sets are unique even after ignoring the order of the clauses.

`heldout(n, mixed=True, split='test')` returns all five frames for 2, 3 or 4
owners. Each frame uses the same 450 scenes, 18 per reserved pair. Changing
the layout condition preserves the assignments. Each contiguous group
contains all owners in the original story order, followed by the same queries
in that order with the **facts** reversed. For each frame there are 1,800,
2,700 or 3,600 prompts respectively. Give the scene credit only when all
`2*n` answers are correct. Also report individual accuracy. A predictor
ignoring the queried name can answer at most one owner per ordering and
cannot solve a complete scene.

The [experiment plan](VARIED.md) compares training streams on the same
three-owner mixed evaluation scenes using `brief` as the primary question.
It also scores `alternate` against `full` on those exact scenes. Uniform
evaluation is available separately through the generator. Four owners test a larger number of facts and longer
prompts together. The shorter question also removes words. Clause length
and wording covary. These comparisons cannot establish a purely positional
mechanism or general language understanding.

Run `.venv/bin/python -B -m unittest curriculum.test_varied_owners -v` for
[checks](../curriculum/test_varied_owners.py) covering the complete paired
training streams at seed 181, both generated evaluation splits, answer
alignment, layout and role balance, word counts, pair isolation and determinism.
No pre-existing language model data or checkpoints are read.
