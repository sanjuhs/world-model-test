# Number agreement with a fresh set of nouns

This [generator](../curriculum/number_transfer.py) supplies 24 new subject
pairs and five pairs of locations. Every subject and location noun is absent
from the [earlier agreement grid](AGREEMENT_DATA.md), including its alternate
number. The pretraining text contains all of these words. The new grid tests
transfer across familiar words that can be excluded from the supervised lessons.

| Prompt | Expected choice |
|---|---|
| The cat beside the boat | is |
| The cats beside the boat | are |
| The cat beside the boats | is |
| The cats beside the boats | are |

There are 120 new four-prompt groups, with all combinations of subject and
location number. Within each pair only the subject token changes. A predictor
that follows the nearest noun gets 50% of individual choices and cannot solve
both subject forms with the same suffix.

## Four combinations

```python
from curriculum import agreement, number_transfer

old, old_nouns, old_suffixes, _, _ = agreement.build()
new, nouns, suffixes, choices, counts = number_transfer.build()
new_subjects = number_transfer.grid(nouns, old_suffixes)
new_locations = number_transfer.grid(old_nouns, suffixes)
bare = new[:, 0, :, :3]
```

| Subjects | Locations | Groups of four | Prompts |
|---|---|---:|---:|
| Earlier | Earlier | 320 | 1,280 |
| Earlier | New | 200 | 800 |
| New | Earlier | 192 | 768 |
| New | New | 120 | 480 |

The new array has shape (24, 10, 2, 6) and NumPy int64 entries. The axes
are subject pair, suffix, subject number and token position. Each adjacent
suffix pair starts with the singular. Each input starts with BOS. Index 2
is the subject and index 5 is the location noun. The 48 distinct bare prompts
use just the first three tokens. Choice IDs are 343 for “ is” and 738 for
“ are”, including the leading space.

The [checks](../curriculum/test_number_transfer.py) verify both continuations
on the full crossover and on the bare prompts. None of the 3,328 full phrases
occurred as a contiguous sequence of words within any training record after
lowercasing and removing punctuation. Bare prompts can occur in training.
Selection used the pretraining text and tokenizer. No checkpoint, output or
held-out text informed the selection.

## Exposure in the four training streams

Word counts match a lowercase form after a space and before a word boundary.
Token counts are the raw frequencies of the space-prefixed IDs, including
occurrences inside longer words. The returned counts use the latter measure.
Both measures include replay. Every form occurs at least 59 times as a whole
word. Words such as “pack”, “roll” and “treat” also occur as verbs. The counts
do not distinguish those uses. Some new forms are rarer than those in the
earlier grid. Differences between grids can therefore reflect word frequency
or ambiguity as well as transfer.

| Subject | Singular words | Plural words | Singular tokens | Plural tokens |
|---|---:|---:|---:|---:|
| balloon / balloons | 418 | 152 | 418 | 152 |
| bean / beans | 122 | 907 | 122 | 907 |
| berry / berries | 156 | 1,039 | 156 | 1,039 |
| branch / branches | 478 | 218 | 478 | 218 |
| butterfly / butterflies | 987 | 87 | 987 | 87 |
| cat / cats | 13,794 | 150 | 14,033 | 150 |
| chicken / chickens | 218 | 59 | 218 | 59 |
| crayon / crayons | 2,412 | 165 | 2,412 | 165 |
| dish / dishes | 303 | 87 | 303 | 87 |
| elephant / elephants | 433 | 79 | 433 | 79 |
| feather / feathers | 411 | 115 | 413 | 115 |
| friend / friends | 9,846 | 17,689 | 9,850 | 17,743 |
| grape / grapes | 190 | 1,299 | 190 | 1,299 |
| kid / kids | 159 | 1,548 | 159 | 1,548 |
| muffin / muffins | 183 | 866 | 183 | 866 |
| nut / nuts | 182 | 121 | 182 | 121 |
| pack / packs | 386 | 2,171 | 534 | 2,171 |
| page / pages | 438 | 104 | 438 | 104 |
| parent / parents | 106 | 329 | 106 | 329 |
| roll / rolls | 1,025 | 1,009 | 1,029 | 1,009 |
| snack / snacks | 1,503 | 107 | 1,503 | 107 |
| stone / stones | 1,876 | 844 | 1,876 | 844 |
| treat / treats | 345 | 337 | 349 | 337 |
| wheel / wheels | 730 | 1,102 | 731 | 1,102 |

The final two columns count the location nouns wherever they occur.

| Singular phrase | Plural phrase | Singular words | Plural words |
|---|---|---:|---:|
| by the car | by the cars | 7,265 | 417 |
| near the house | near the houses | 5,978 | 118 |
| beside the boat | beside the boats | 4,109 | 139 |
| behind the bush | behind the bushes | 1,144 | 82 |
| beside the swing | beside the swings | 1,553 | 344 |

Reuse of subjects and locations makes prompts dependent. Report subject-level
variation and complete groups alongside individual choices. Comparing two verb
scores tests preference among the supplied choices. It does not test free
generation of the correct word.

Run `.venv/bin/python -B -m unittest curriculum.test_number_transfer -v`
from the repository root to repeat the checks.
