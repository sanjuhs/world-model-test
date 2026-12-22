# All short answers · test

The exam covers 3,086 questions across four lessons. A successful group requires a correct answer on every member. There are 202 matched groups.

Each model uses its final exit and the full vocabulary. A hit requires the entire greedy token sequence including punctuation and EOS. The scorer checks every argmax on the reference prefixes. This is equivalent to free greedy exact match because a single wrong token makes an exact answer impossible. No answer choices are supplied.

**Oracle task majority** gets the task name from metadata and always predicts that task’s most frequent short answer across all four training stages including replay. Ties use lexicographic order. Models receive the passage and question only.

## Results by checkpoint

| Model | Seed | Exact | Whole groups | Lesson 1 | Lesson 2 | Lesson 3 | Lesson 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Oracle task majority | — | 314/3086 (10.2%) | 0/202 (0.0%) | 70/1051 (6.7%) | 93/796 (11.7%) | 93/717 (13.0%) | 58/522 (11.1%) |
| signed | 101 | 343/3086 (11.1%) | 6/202 (3.0%) | 113/1051 (10.8%) | 92/796 (11.6%) | 80/717 (11.2%) | 58/522 (11.1%) |
| signed | 202 | 474/3086 (15.4%) | 11/202 (5.4%) | 161/1051 (15.3%) | 123/796 (15.5%) | 113/717 (15.8%) | 77/522 (14.8%) |
| signed | 303 | 435/3086 (14.1%) | 3/202 (1.5%) | 153/1051 (14.6%) | 132/796 (16.6%) | 83/717 (11.6%) | 67/522 (12.8%) |
| A | 101 | 81/3086 (2.6%) | 0/202 (0.0%) | 8/1051 (0.8%) | 15/796 (1.9%) | 26/717 (3.6%) | 32/522 (6.1%) |
| A | 202 | 106/3086 (3.4%) | 1/202 (0.5%) | 10/1051 (1.0%) | 30/796 (3.8%) | 21/717 (2.9%) | 45/522 (8.6%) |
| A | 303 | 98/3086 (3.2%) | 0/202 (0.0%) | 19/1051 (1.8%) | 32/796 (4.0%) | 14/717 (2.0%) | 33/522 (6.3%) |
| B | 101 | 88/3086 (2.9%) | 0/202 (0.0%) | 19/1051 (1.8%) | 30/796 (3.8%) | 10/717 (1.4%) | 29/522 (5.6%) |
| B | 202 | 134/3086 (4.3%) | 0/202 (0.0%) | 23/1051 (2.2%) | 44/796 (5.5%) | 25/717 (3.5%) | 42/522 (8.0%) |
| B | 303 | 173/3086 (5.6%) | 0/202 (0.0%) | 19/1051 (1.8%) | 70/796 (8.8%) | 58/717 (8.1%) | 26/522 (5.0%) |
| C | 101 | 115/3086 (3.7%) | 0/202 (0.0%) | 23/1051 (2.2%) | 44/796 (5.5%) | 19/717 (2.6%) | 29/522 (5.6%) |
| C | 202 | 142/3086 (4.6%) | 0/202 (0.0%) | 12/1051 (1.1%) | 18/796 (2.3%) | 72/717 (10.0%) | 40/522 (7.7%) |
| C | 303 | 194/3086 (6.3%) | 0/202 (0.0%) | 24/1051 (2.3%) | 61/796 (7.7%) | 66/717 (9.2%) | 43/522 (8.2%) |

## Results by task

Model columns give the mean accuracy over the available seeds for each architecture. The prompt count is per seed. Tasks that occur in multiple lessons are pooled. Complete group results below apply only to the matched subsets. The JSON summary preserves every seed and task separately.

| Task | Questions | Oracle task majority | signed (3 seeds) | A (3 seeds) | B (3 seeds) | C (3 seeds) |
|---|---:|---:|---:|---:|---:|---:|
| actual location | 5 | 0.0% | 13.3% | 0.0% | 0.0% | 13.3% |
| addition | 36 | 11.1% | 1.9% | 0.0% | 0.0% | 0.0% |
| alphabet | 28 | 0.0% | 0.0% | 2.4% | 0.0% | 6.0% |
| badge color | 16 | 56.2% | 39.6% | 14.6% | 37.5% | 25.0% |
| belief | 22 | 0.0% | 15.2% | 0.0% | 1.5% | 0.0% |
| belief location | 58 | 8.6% | 11.5% | 4.6% | 2.9% | 5.7% |
| cause | 32 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| comparison | 43 | 0.0% | 3.9% | 0.0% | 0.0% | 0.0% |
| counting | 29 | 6.9% | 0.0% | 0.0% | 6.9% | 0.0% |
| dialogue access | 10 | 60.0% | 53.3% | 40.0% | 46.7% | 26.7% |
| dialogue belief | 14 | 0.0% | 16.7% | 0.0% | 2.4% | 11.9% |
| directions | 35 | 14.3% | 7.6% | 0.0% | 0.0% | 0.0% |
| emotion | 25 | 32.0% | 4.0% | 4.0% | 6.7% | 4.0% |
| eng article | 42 | 42.9% | 0.0% | 4.8% | 0.0% | 4.8% |
| eng comparison | 14 | 7.1% | 16.7% | 0.0% | 0.0% | 0.0% |
| eng figure | 31 | 48.4% | 28.0% | 32.3% | 21.5% | 19.4% |
| eng meaning | 26 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| eng noun kind | 21 | 33.3% | 14.3% | 1.6% | 1.6% | 0.0% |
| eng plural | 53 | 1.9% | 0.0% | 1.3% | 0.6% | 0.0% |
| eng property | 18 | 5.6% | 1.9% | 0.0% | 0.0% | 0.0% |
| eng quantity | 37 | 45.9% | 18.9% | 1.8% | 36.0% | 36.0% |
| eng simile | 37 | 37.8% | 49.5% | 10.8% | 14.4% | 27.9% |
| eng unit | 16 | 25.0% | 6.2% | 0.0% | 0.0% | 0.0% |
| find container | 88 | 12.5% | 27.3% | 9.1% | 10.6% | 6.1% |
| identify item | 148 | 4.1% | 40.3% | 0.0% | 0.0% | 0.5% |
| keeping | 81 | 0.0% | 11.9% | 1.6% | 0.0% | 0.8% |
| letter | 21 | 9.5% | 3.2% | 0.0% | 0.0% | 0.0% |
| likes | 67 | 25.4% | 32.8% | 4.5% | 16.4% | 14.9% |
| location change | 30 | 3.3% | 15.6% | 2.2% | 0.0% | 0.0% |
| motive | 35 | 0.0% | 21.0% | 1.0% | 0.0% | 0.0% |
| multiplication | 48 | 0.0% | 0.7% | 4.9% | 0.0% | 0.0% |
| multistep arithmetic | 30 | 13.3% | 0.0% | 0.0% | 0.0% | 0.0% |
| named speaker | 89 | 1.1% | 21.3% | 0.4% | 1.1% | 0.4% |
| noun category | 29 | 13.8% | 5.7% | 5.7% | 5.7% | 2.3% |
| num build number | 32 | 0.0% | 7.3% | 1.0% | 0.0% | 0.0% |
| num division | 40 | 7.5% | 5.0% | 0.0% | 0.0% | 3.3% |
| num fraction of | 24 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| num inequality | 24 | 45.8% | 0.0% | 0.0% | 5.6% | 0.0% |
| num numeral | 54 | 7.4% | 11.7% | 1.9% | 2.5% | 3.7% |
| num order | 38 | 0.0% | 17.5% | 4.4% | 3.5% | 3.5% |
| num pattern | 38 | 0.0% | 1.8% | 0.0% | 0.0% | 0.0% |
| num place digit | 35 | 0.0% | 3.8% | 0.0% | 0.0% | 1.0% |
| num place value | 32 | 0.0% | 11.5% | 0.0% | 1.0% | 0.0% |
| num sharing | 39 | 0.0% | 4.3% | 0.0% | 0.0% | 2.6% |
| num simplify | 30 | 6.7% | 2.2% | 0.0% | 0.0% | 0.0% |
| num two step | 22 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| num unit | 25 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| num word | 51 | 9.8% | 1.3% | 0.0% | 0.0% | 0.0% |
| number order | 21 | 0.0% | 7.9% | 0.0% | 0.0% | 0.0% |
| object cause | 63 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| object find use | 37 | 0.0% | 6.3% | 0.0% | 0.0% | 0.0% |
| object identification | 22 | 9.1% | 0.0% | 0.0% | 0.0% | 0.0% |
| object kind | 36 | 11.1% | 2.8% | 0.0% | 0.0% | 0.0% |
| object link | 68 | 0.0% | 31.4% | 0.0% | 0.0% | 0.0% |
| object location | 41 | 7.3% | 1.6% | 0.0% | 2.4% | 1.6% |
| object owner use | 71 | 0.0% | 3.8% | 0.0% | 0.0% | 0.0% |
| object part | 85 | 4.7% | 0.0% | 0.0% | 0.0% | 0.0% |
| object perspective use | 26 | 0.0% | 11.5% | 0.0% | 0.0% | 0.0% |
| object place | 55 | 1.8% | 9.7% | 0.0% | 3.0% | 0.6% |
| object transfer | 28 | 0.0% | 4.8% | 0.0% | 0.0% | 0.0% |
| object use | 38 | 0.0% | 14.0% | 0.0% | 0.0% | 0.0% |
| owner binding | 35 | 0.0% | 7.6% | 0.0% | 0.0% | 0.0% |
| permission | 19 | 47.4% | 59.6% | 31.6% | 31.6% | 40.4% |
| place binding | 30 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| place change | 33 | 3.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| preference | 39 | 30.8% | 31.6% | 14.5% | 24.8% | 18.8% |
| preference evidence | 96 | 50.0% | 8.3% | 0.0% | 16.7% | 32.3% |
| pronoun referent | 32 | 0.0% | 15.6% | 0.0% | 0.0% | 0.0% |
| quoted ownership | 55 | 3.6% | 26.7% | 0.6% | 0.0% | 2.4% |
| reading qa | 39 | 0.0% | 10.3% | 0.0% | 0.0% | 0.0% |
| reality | 18 | 0.0% | 25.9% | 5.6% | 1.9% | 0.0% |
| reasoning | 31 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| revised want | 28 | 7.1% | 22.6% | 0.0% | 3.6% | 9.5% |
| speaker belief | 3 | 100.0% | 88.9% | 22.2% | 33.3% | 77.8% |
| speaker goal | 3 | 0.0% | 22.2% | 0.0% | 0.0% | 0.0% |
| spelling | 28 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| statement accuracy | 10 | 80.0% | 53.3% | 46.7% | 70.0% | 56.7% |
| statement kind | 52 | 23.1% | 45.5% | 28.2% | 19.2% | 23.7% |
| subtraction | 38 | 0.0% | 0.0% | 0.0% | 0.9% | 0.9% |
| turn roles | 33 | 0.0% | 30.3% | 1.0% | 4.0% | 3.0% |
| viewpoint rewrite | 26 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| witness | 20 | 65.0% | 70.0% | 56.7% | 30.0% | 33.3% |
| word sense | 29 | 6.9% | 3.4% | 4.6% | 1.1% | 2.3% |

### Complete matched groups

Each statement group has four members. Every other matched group has two.

| Task | Groups | Oracle task majority | signed (3 seeds) | A (3 seeds) | B (3 seeds) | C (3 seeds) |
|---|---:|---:|---:|---:|---:|---:|
| belief location | 29 | 0.0% | 0.0% | 1.1% | 0.0% | 0.0% |
| find container | 44 | 0.0% | 3.0% | 0.0% | 0.0% | 0.0% |
| identify item | 74 | 0.0% | 7.2% | 0.0% | 0.0% | 0.0% |
| preference evidence | 48 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| statement kind | 7 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

Short-answer exact match excludes story modeling and open writing. It can reject a plausible paraphrase and rewards copying when the answer is present. The original social templates admit shortcuts. See the [curriculum review](../../../corpus_review.md).

[Full metrics, baseline answers and hashes](summary.json)
