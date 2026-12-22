# Choosing “is” or “are” across an intervening noun

The [generator](../curriculum/agreement.py) crosses 40 concrete subject pairs
with eight pairs of prepositional phrases. Each subject appears as both a
singular and a plural. Each intervening noun also appears in both forms.

| Prompt | Expected next word |
|---|---|
| The bird by the tree | is |
| The birds by the tree | are |
| The bird by the trees | is |
| The birds by the trees | are |

The 320 groups of four contain 1,280 distinct prompts. In half the prompts the
nearest noun has the wrong number for agreement. A rule following just that
noun gets 50% of individual choices and zero complete subject pairs. Repeated
nouns and suffixes make the groups statistically dependent. The two choices
test relative preference even when a different continuation is more likely.

## Interface

```python
from curriculum.agreement import build
prompts, nouns, suffixes, choices, counts = build()
bare = prompts[:, 0, :, :3]
```

The NumPy int64 array has shape (40, 16, 2, 6). Positions 0 and 1 contain
BOS and “The”. Position 2 is the only token that differs within each subject
pair. Index 0 on the number axis is singular and index 1 is plural. Three
more tokens encode the suffix. Suffix indices 0 and 1 form a pair, followed
by 2 and 3, and so on. Only position 5 changes inside each suffix pair.
The two continuation IDs are 343 for “ is” and 738 for “ are”, including
the leading space. The 80 bare prompts use the first three tokens once per
subject form. They can occur in training.

| Singular suffix | Plural suffix |
|---|---|
| in the picture | in the pictures |
| by the tree | by the trees |
| near the flower | near the flowers |
| beside the basket | beside the baskets |
| behind the box | behind the boxes |
| near the rock | near the rocks |
| by the bag | by the bags |
| beside the plant | beside the plants |

## Training counts

Each row gives occurrences of the two space-prefixed token IDs in the four
training binaries. Counts include replay and uses inside longer words.
A separate word-boundary check found at least 200 standalone space-prefixed
occurrences of every form. None of the full prompts occurred as consecutive
words in a training record after lowercasing and removing punctuation. The
subjects and suffixes were selected with the training data in view.

| Singular | Plural | Singular count | Plural count |
|---|---|---:|---:|
| animal | animals | 1,072 | 2,428 |
| ant | ants | 827 | 633 |
| apple | apples | 5,573 | 1,685 |
| ball | balls | 13,789 | 979 |
| banana | bananas | 4,593 | 1,295 |
| bell | bells | 3,760 | 717 |
| bird | birds | 15,222 | 1,888 |
| block | blocks | 1,690 | 3,021 |
| book | books | 6,218 | 1,700 |
| bug | bugs | 2,578 | 316 |
| cake | cakes | 1,417 | 966 |
| card | cards | 18,656 | 4,072 |
| carrot | carrots | 4,259 | 1,279 |
| cherry | cherries | 3,080 | 1,191 |
| coin | coins | 4,560 | 1,714 |
| cookie | cookies | 891 | 1,393 |
| cup | cups | 4,138 | 1,825 |
| drum | drums | 4,269 | 679 |
| duck | ducks | 1,086 | 201 |
| egg | eggs | 1,118 | 372 |
| fig | figs | 2,786 | 887 |
| hat | hats | 4,998 | 760 |
| key | keys | 2,367 | 857 |
| lemon | lemons | 4,401 | 1,173 |
| letter | letters | 3,624 | 1,152 |
| melon | melons | 3,253 | 893 |
| onion | onions | 3,412 | 295 |
| orange | oranges | 4,528 | 1,193 |
| peach | peaches | 3,438 | 1,192 |
| pear | pears | 4,840 | 1,137 |
| plum | plums | 3,516 | 1,215 |
| ring | rings | 2,203 | 730 |
| seed | seeds | 772 | 567 |
| shell | shells | 3,297 | 1,785 |
| shoe | shoes | 1,192 | 499 |
| sock | socks | 2,784 | 923 |
| spoon | spoons | 4,146 | 734 |
| stamp | stamps | 1,379 | 1,661 |
| stick | sticks | 4,153 | 1,104 |
| toy | toys | 12,575 | 4,630 |

Run `.venv/bin/python -B -m unittest curriculum.test_agreement -v` to repeat
the [checks](../curriculum/test_agreement.py). These use only the existing
tokenizer, training streams and training text. They verify all full prompts,
both possible continuations for full and bare prompts, token counts and the
absence of complete training phrases.
