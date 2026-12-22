# Did the models transfer to v1 when answer strings were familiar?

These are the same 139 v1 validation pairs for all three signed ReLU models at seed 101. Within each pair the question stays fixed, the passages have equal token lengths, and the correct answer changes. An answer is seen if its exact suffix string occurs as an answer in any v2 wave-one training QA record.

| Training outputs | Model | Pairs | Both generated | Both preferred | Reversed | Unchanged | Tied |
|---|---|---:|---:|---:|---:|---:|---:|
| Both seen | Ordinary | 33 | 0 | 0 | 0 | 33 | 0 |
| Both seen | Answer | 33 | 0 | 0 | 1 | 32 | 0 |
| Both seen | Contrast | 33 | 0 | 0 | 2 | 31 | 0 |
| Neither seen | Ordinary | 106 | 0 | 3 | 2 | 101 | 0 |
| Neither seen | Answer | 106 | 0 | 5 | 1 | 100 | 0 |
| Neither seen | Contrast | 106 | 0 | 0 | 0 | 106 | 0 |

Both generated requires the complete correct answer on each passage, including punctuation and the end marker. Both preferred compares the likelihoods of the two possible answers, requiring the right one to win on each passage. Reversed favors the incorrect answer twice. Unchanged favors the same answer for both passages. The last four columns partition the pairwise preference outcomes.

## Matched changes from ordinary training

| Training outputs | Intervention | Generated gained | Generated lost | Preferred gained | Preferred lost |
|---|---|---:|---:|---:|---:|
| Both seen | Answer | 0 | 0 | 0 | 0 |
| Both seen | Contrast | 0 | 0 | 0 | 0 |
| Neither seen | Answer | 0 | 0 | 5 | 3 |
| Neither seen | Contrast | 0 | 0 | 0 | 3 |

## Why the two sets differ

* **Both seen** covers 8 groups and 27 unique prompts across statement_kind (33).
* **Neither seen** covers 106 groups and 212 unique prompts across belief_location (3), find_container (23), identify_item (35), preference_evidence (45).

The familiar labels occur exclusively in statement classification. Different tasks make up the unseen set. Several pairs reuse prompts from the same group. These results cannot isolate the effect of label familiarity or provide independent replication. An unseen QA answer may still appear in prose or use familiar subwords. This comparison is descriptive and leaves the original decision rule intact.

[Matched outcomes by task and ID](transfer.json) · [Training audit](README.md) · [Analysis code](../../../phase15_transfer.py)

    .venv/bin/python -B -m positive_lab.phase15_transfer
