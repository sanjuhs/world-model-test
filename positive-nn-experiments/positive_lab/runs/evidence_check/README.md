# Does the answer depend on the passage?

Validation only. Original means the frozen eight-layer model. Whole and answer refer to two separate supervised continuations on the same question records. All full-prompt scores are recomputed from saved weights and checked against the training report.

Full and blank context compare all 3,088 questions. Matched and shuffled compare a subset of 2,909 questions. A shuffled donor comes from a different example group with the same task, lesson and token count. A blank context changes the length and may be unfamiliar. Comparing within each pair of columns controls which questions were scored.

The last comparison uses 278 directed changes within matched groups of the same length. The question stays identical, but the passage now calls for a different label. Both columns check whether the original answer was emitted. The final column checks whether every answer in each of 189 original groups was right. All values are mean percentages across the seeds listed.

| Model | Seeds | Condition | Full | Blank | Matched | Shuffled | Before swap | Retains old answer | Whole groups |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| signed | 101, 202, 303 | original | 8.50% | 1.96% | 8.07% | 3.69% | 19.42% | 16.67% | 1.23% |
| signed | 101, 202, 303 | whole | 10.00% | 2.19% | 9.51% | 3.92% | 23.02% | 18.94% | 0.53% |
| signed | 101, 202, 303 | answer | 12.20% | 2.71% | 11.55% | 4.51% | 26.50% | 22.18% | 1.94% |
| A | 101, 202, 303 | original | 2.02% | 1.94% | 1.78% | 1.56% | 6.00% | 4.56% | 0.00% |
| A | 101, 202, 303 | whole | 2.71% | 2.35% | 2.46% | 2.14% | 5.52% | 4.32% | 0.00% |
| A | 101, 202, 303 | answer | 3.80% | 3.03% | 3.53% | 3.01% | 11.27% | 10.07% | 0.35% |
| B | 101, 202, 303 | original | 3.13% | 2.33% | 2.85% | 2.62% | 5.28% | 4.44% | 0.00% |
| B | 101, 202, 303 | whole | 4.08% | 3.21% | 3.82% | 3.51% | 5.88% | 4.56% | 0.00% |
| B | 101, 202, 303 | answer | 5.36% | 4.11% | 5.01% | 4.82% | 8.99% | 9.11% | 0.18% |
| C | 101, 202, 303 | original | 3.38% | 3.08% | 3.15% | 3.44% | 9.71% | 8.75% | 0.18% |
| C | 101, 202, 303 | whole | 4.23% | 3.13% | 3.95% | 3.90% | 7.91% | 7.19% | 0.18% |
| C | 101, 202, 303 | answer | 5.76% | 4.60% | 5.42% | 5.11% | 10.19% | 9.83% | 0.18% |
| tied_B | 101, 202, 303 | original | 3.38% | 3.69% | 3.00% | 3.06% | 11.87% | 10.67% | 0.00% |
| tied_B | 101, 202, 303 | whole | 3.55% | 2.89% | 3.23% | 2.89% | 8.99% | 7.79% | 0.71% |
| tied_B | 101, 202, 303 | answer | 5.53% | 4.92% | 5.21% | 4.70% | 16.19% | 16.55% | 0.35% |
| tied_signed | 101, 202, 303 | original | 6.94% | 2.21% | 6.57% | 4.78% | 21.34% | 16.31% | 1.23% |
| tied_signed | 101, 202, 303 | whole | 8.44% | 2.21% | 7.95% | 5.01% | 23.98% | 20.74% | 2.65% |
| tied_signed | 101, 202, 303 | answer | 10.35% | 2.57% | 9.85% | 5.47% | 23.74% | 20.14% | 4.41% |

Shuffled text can incidentally support the same answer or make the question impossible. A wrong old answer after a swap could change to another wrong answer. Differences alone cannot establish reasoning. Templates, direct copying and punctuation can explain changes. Use whole-group scores to check whether the correct output follows each assignment.

[Continuation study](../answer_loss/README.md) · [Passage controls](../../evidence_check.py) · [Replay code](../../evidence_report.py)
