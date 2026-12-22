# All short answers · validation

The exam covers 3,088 questions across four lessons. A successful group requires a correct answer on every member. There are 189 matched groups.

Each model uses its final exit and the full vocabulary. A hit requires the entire greedy token sequence including punctuation and EOS. The scorer checks every argmax on the reference prefixes. This is equivalent to free greedy exact match because a single wrong token makes an exact answer impossible. No answer choices are supplied.

**Oracle task majority** gets the task name from metadata and always predicts that task’s most frequent short answer across all four training stages including replay. Ties use lexicographic order. Models receive the passage and question only.

## Results by checkpoint

| Model | Seed | Exact | Whole groups | Lesson 1 | Lesson 2 | Lesson 3 | Lesson 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Oracle task majority | — | 307/3088 (9.9%) | 0/189 (0.0%) | 81/1045 (7.8%) | 99/804 (12.3%) | 86/717 (12.0%) | 41/522 (7.9%) |
| signed | 101 | 235/3088 (7.6%) | 2/189 (1.1%) | 72/1045 (6.9%) | 54/804 (6.7%) | 64/717 (8.9%) | 45/522 (8.6%) |
| signed | 202 | 289/3088 (9.4%) | 4/189 (2.1%) | 114/1045 (10.9%) | 46/804 (5.7%) | 86/717 (12.0%) | 43/522 (8.2%) |
| signed | 303 | 263/3088 (8.5%) | 1/189 (0.5%) | 54/1045 (5.2%) | 85/804 (10.6%) | 64/717 (8.9%) | 60/522 (11.5%) |
| A | 101 | 38/3088 (1.2%) | 0/189 (0.0%) | 5/1045 (0.5%) | 7/804 (0.9%) | 13/717 (1.8%) | 13/522 (2.5%) |
| A | 202 | 68/3088 (2.2%) | 0/189 (0.0%) | 8/1045 (0.8%) | 14/804 (1.7%) | 17/717 (2.4%) | 29/522 (5.6%) |
| A | 303 | 81/3088 (2.6%) | 0/189 (0.0%) | 12/1045 (1.1%) | 27/804 (3.4%) | 21/717 (2.9%) | 21/522 (4.0%) |
| B | 101 | 83/3088 (2.7%) | 0/189 (0.0%) | 12/1045 (1.1%) | 29/804 (3.6%) | 14/717 (2.0%) | 28/522 (5.4%) |
| B | 202 | 118/3088 (3.8%) | 0/189 (0.0%) | 19/1045 (1.8%) | 48/804 (6.0%) | 13/717 (1.8%) | 38/522 (7.3%) |
| B | 303 | 89/3088 (2.9%) | 0/189 (0.0%) | 10/1045 (1.0%) | 48/804 (6.0%) | 7/717 (1.0%) | 24/522 (4.6%) |
| C | 101 | 111/3088 (3.6%) | 0/189 (0.0%) | 10/1045 (1.0%) | 50/804 (6.2%) | 17/717 (2.4%) | 34/522 (6.5%) |
| C | 202 | 106/3088 (3.4%) | 1/189 (0.5%) | 10/1045 (1.0%) | 32/804 (4.0%) | 38/717 (5.3%) | 26/522 (5.0%) |
| C | 303 | 96/3088 (3.1%) | 0/189 (0.0%) | 15/1045 (1.4%) | 42/804 (5.2%) | 15/717 (2.1%) | 24/522 (4.6%) |

## Results by task

Model columns give the mean accuracy over the available seeds for each architecture. The prompt count is per seed. Tasks that occur in multiple lessons are pooled. Complete group results below apply only to the matched subsets. The JSON summary preserves every seed and task separately.

| Task | Questions | Oracle task majority | signed (3 seeds) | A (3 seeds) | B (3 seeds) | C (3 seeds) |
|---|---:|---:|---:|---:|---:|---:|
| actual location | 5 | 0.0% | 26.7% | 0.0% | 0.0% | 0.0% |
| addition | 42 | 0.0% | 0.0% | 0.0% | 0.0% | 0.8% |
| alphabet | 15 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| badge color | 15 | 53.3% | 44.4% | 15.6% | 37.8% | 22.2% |
| belief | 14 | 7.1% | 26.2% | 2.4% | 0.0% | 0.0% |
| belief location | 54 | 11.1% | 1.9% | 1.9% | 5.6% | 1.2% |
| cause | 30 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| comparison | 49 | 0.0% | 0.7% | 0.0% | 0.0% | 0.0% |
| counting | 30 | 23.3% | 3.3% | 0.0% | 1.1% | 0.0% |
| dialogue access | 9 | 55.6% | 44.4% | 7.4% | 44.4% | 22.2% |
| dialogue belief | 12 | 16.7% | 19.4% | 2.8% | 13.9% | 5.6% |
| directions | 36 | 22.2% | 8.3% | 0.0% | 0.0% | 0.0% |
| emotion | 31 | 19.4% | 15.1% | 8.6% | 7.5% | 6.5% |
| eng article | 48 | 52.1% | 6.2% | 2.8% | 0.0% | 2.1% |
| eng comparison | 20 | 0.0% | 16.7% | 0.0% | 0.0% | 0.0% |
| eng figure | 28 | 32.1% | 27.4% | 21.4% | 22.6% | 31.0% |
| eng meaning | 27 | 0.0% | 6.2% | 0.0% | 0.0% | 0.0% |
| eng noun kind | 12 | 66.7% | 13.9% | 5.6% | 0.0% | 0.0% |
| eng plural | 50 | 0.0% | 0.0% | 0.0% | 2.0% | 0.0% |
| eng property | 23 | 8.7% | 4.3% | 0.0% | 0.0% | 0.0% |
| eng quantity | 40 | 50.0% | 13.3% | 0.0% | 23.3% | 16.7% |
| eng simile | 27 | 44.4% | 33.3% | 9.9% | 17.3% | 29.6% |
| eng unit | 16 | 18.8% | 14.6% | 2.1% | 2.1% | 0.0% |
| find container | 88 | 13.6% | 12.5% | 3.8% | 6.4% | 8.3% |
| identify item | 130 | 4.6% | 17.4% | 0.8% | 1.3% | 1.5% |
| keeping | 71 | 0.0% | 11.3% | 0.9% | 0.0% | 0.0% |
| letter | 23 | 21.7% | 0.0% | 0.0% | 0.0% | 0.0% |
| likes | 70 | 18.6% | 19.5% | 1.0% | 12.4% | 7.6% |
| location change | 42 | 0.0% | 14.3% | 0.0% | 0.0% | 0.8% |
| motive | 48 | 6.2% | 11.8% | 0.0% | 0.0% | 0.0% |
| multiplication | 46 | 0.0% | 2.9% | 2.2% | 0.0% | 2.2% |
| multistep arithmetic | 37 | 0.0% | 0.0% | 0.9% | 0.0% | 0.0% |
| named speaker | 85 | 1.2% | 12.9% | 0.4% | 0.0% | 0.4% |
| noun category | 27 | 25.9% | 8.6% | 0.0% | 2.5% | 3.7% |
| num build number | 32 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| num division | 47 | 4.3% | 1.4% | 2.1% | 2.1% | 0.7% |
| num fraction of | 26 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| num inequality | 32 | 53.1% | 0.0% | 0.0% | 12.5% | 35.4% |
| num numeral | 53 | 5.7% | 15.1% | 5.0% | 2.5% | 3.8% |
| num order | 58 | 0.0% | 0.0% | 1.7% | 0.0% | 0.0% |
| num pattern | 39 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| num place digit | 29 | 0.0% | 1.1% | 5.7% | 2.3% | 9.2% |
| num place value | 33 | 6.1% | 5.1% | 4.0% | 4.0% | 2.0% |
| num sharing | 30 | 6.7% | 4.4% | 0.0% | 0.0% | 0.0% |
| num simplify | 33 | 3.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| num two step | 23 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| num unit | 23 | 0.0% | 1.4% | 0.0% | 0.0% | 0.0% |
| num word | 54 | 5.6% | 0.6% | 1.2% | 0.0% | 0.0% |
| number order | 27 | 0.0% | 1.2% | 0.0% | 0.0% | 0.0% |
| object cause | 66 | 3.0% | 0.5% | 0.0% | 0.0% | 0.0% |
| object find use | 31 | 3.2% | 8.6% | 0.0% | 0.0% | 0.0% |
| object identification | 26 | 0.0% | 1.3% | 0.0% | 0.0% | 0.0% |
| object kind | 46 | 2.2% | 0.0% | 0.0% | 0.0% | 0.0% |
| object link | 76 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| object location | 41 | 4.9% | 0.0% | 0.0% | 0.0% | 0.0% |
| object owner use | 69 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| object part | 83 | 8.4% | 0.0% | 0.0% | 0.0% | 0.0% |
| object perspective use | 32 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| object place | 51 | 9.8% | 5.2% | 0.0% | 0.0% | 0.0% |
| object transfer | 28 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| object use | 43 | 2.3% | 15.5% | 0.0% | 0.0% | 0.0% |
| owner binding | 23 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| permission | 13 | 30.8% | 25.6% | 17.9% | 28.2% | 28.2% |
| place binding | 34 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| place change | 36 | 5.6% | 1.9% | 0.0% | 1.9% | 0.0% |
| preference | 32 | 31.2% | 22.9% | 7.3% | 30.2% | 11.5% |
| preference evidence | 90 | 50.0% | 16.7% | 3.7% | 0.0% | 9.3% |
| pronoun referent | 40 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| quoted ownership | 44 | 2.3% | 25.8% | 0.8% | 0.8% | 1.5% |
| reading qa | 41 | 2.4% | 0.0% | 0.0% | 0.0% | 0.0% |
| reality | 16 | 0.0% | 33.3% | 0.0% | 0.0% | 0.0% |
| reasoning | 30 | 0.0% | 1.1% | 0.0% | 0.0% | 0.0% |
| revised want | 30 | 0.0% | 22.2% | 3.3% | 2.2% | 5.6% |
| speaker belief | 1 | 0.0% | 66.7% | 0.0% | 0.0% | 0.0% |
| speaker goal | 5 | 0.0% | 6.7% | 0.0% | 0.0% | 0.0% |
| spelling | 29 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| statement accuracy | 4 | 50.0% | 25.0% | 33.3% | 33.3% | 41.7% |
| statement kind | 51 | 25.5% | 41.8% | 20.3% | 24.2% | 24.8% |
| subtraction | 35 | 8.6% | 0.0% | 0.0% | 1.9% | 1.9% |
| turn roles | 25 | 0.0% | 22.7% | 0.0% | 0.0% | 0.0% |
| viewpoint rewrite | 29 | 0.0% | 4.6% | 0.0% | 0.0% | 0.0% |
| witness | 14 | 28.6% | 69.0% | 42.9% | 23.8% | 26.2% |
| word sense | 35 | 11.4% | 5.7% | 3.8% | 1.0% | 0.0% |

### Complete matched groups

Each statement group has four members. Every other matched group has two.

| Task | Groups | Oracle task majority | signed (3 seeds) | A (3 seeds) | B (3 seeds) | C (3 seeds) |
|---|---:|---:|---:|---:|---:|---:|
| belief location | 27 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| find container | 44 | 0.0% | 1.5% | 0.0% | 0.0% | 0.0% |
| identify item | 65 | 0.0% | 2.1% | 0.0% | 0.0% | 0.0% |
| preference evidence | 45 | 0.0% | 0.7% | 0.0% | 0.0% | 0.7% |
| statement kind | 8 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

Short-answer exact match excludes story modeling and open writing. It can reject a plausible paraphrase and rewards copying when the answer is present. The original social templates admit shortcuts. See the [curriculum review](../../../corpus_review.md).

[Full metrics, baseline answers and hashes](summary.json)
