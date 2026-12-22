# What did the speaker models actually generate?

All three frozen seed-101 models replayed the [name substitutions](NAMES.md). Every pool reproduced the exact-answer and whole-family counts. Original responses also matched the saved generated tokens. The synthetic substitutions reuse 24 underlying validation families.

## Wave-one name exposure

Each length counts tokens in a name with a leading space, excluding punctuation. Prose counts case-sensitive whole-word mentions in 42,068 training stories, dialogues and creative texts. Answer counts require an entire name as the answer.

| Pool | Names | Length × names | Speaker answers | All QA answers | Prose mentions | Median per name | Range |
|---|---:|---|---:|---:|---:|---:|---:|
| original | 10 | 2 × 6, 3 × 2, 4 × 2 | 0 | 1,299 | 70 | 4.5 | 0–25 |
| other | 16 | 1 × 16 | 0 | 0 | 51,318 | 1035.5 | 223–19730 |
| familiar | 35 | 1 × 35 | 5,234 | 9,251 | 59,997 | 10 | 0–28513 |

## Exact output categories

Alternative means the other person in the story. Outside familiar means a training speaker name absent from the pair. Other includes malformed or unfinished responses. Matching uses the entire token sequence through punctuation and the end marker. Generation stops after 16 tokens. The four columns partition all prompts.

| Model | Pool | Prompts | Correct | Alternative | Outside familiar | Other | Complete families |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | original | 48 | 7 | 7 | 18 | 16 | 0/24 |
| baseline | other | 384 | 94 | 33 | 64 | 193 | 6/192 |
| baseline | familiar | 384 | 383 | 0 | 1 | 0 | 191/192 |
| answer | original | 48 | 19 | 10 | 11 | 8 | 3/24 |
| answer | other | 384 | 76 | 2 | 277 | 29 | 7/192 |
| answer | familiar | 384 | 384 | 0 | 0 | 0 | 192/192 |
| contrast | original | 48 | 0 | 0 | 48 | 0 | 0/24 |
| contrast | other | 384 | 33 | 4 | 297 | 50 | 0/192 |
| contrast | familiar | 384 | 361 | 0 | 23 | 0 | 171/192 |

## Most frequent complete answers on all 636 v2 questions

A fresh unrestricted decode matched every archived output token. Frequencies exclude unfinished answers. Reuse across different questions can reflect shared valid answers.

| Model | Finished | Distinct | Five most frequent answers and counts |
|---|---:|---:|---|
| baseline | 633 | 150 | “lemons.” (30), “sad.” (25), “The picture.” (21), “lie.” (19), “the white box.” (18) |
| answer | 635 | 172 | “lie.” (42), “Gail.” (15), “curious.” (14), “Ron.” (12), “The mitten.” (10) |
| contrast | 636 | 53 | “The picture.” (125), “The suitcase.” (119), “Gwen.” (64), “rolls.” (55), “The leaf.” (29) |

Name exposure, tokenization and context differ together. The two single-token pools help separate segmentation from familiarity, but this comparison cannot isolate why the models favor particular names. See the [question-change check](SPEAKER.md) for role transfer.

[Per-name and per-prompt results](outputs.json) · [Code](../../../phase15_name_outputs.py)
