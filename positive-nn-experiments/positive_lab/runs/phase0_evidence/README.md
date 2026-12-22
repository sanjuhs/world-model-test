# Does changing the passage change the answer?

Each frozen decoder answered 3,088 validation questions with and without the passage. For 2,909 of those questions, we also replaced the passage with one from a different group in the same lesson and task, preserving prompt length. The question and target answer stayed fixed. Exact match requires every token through punctuation and end of sequence.

| Model | Seed | Full | Blank | Matched | Shuffled | Matched − shuffled | Log probability gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| nonneg_asym | 101 | 4.21% | 1.20% | 3.88% | 3.88% | +0.00 pp | +0.1146 |
| nonneg_cp | 101 | 4.40% | 1.75% | 4.13% | 3.85% | +0.28 pp | -0.0766 |
| true_transformer | 101 | 5.63% | 1.98% | 5.50% | 3.68% | +1.82 pp | +1.2811 |
| semi_nonnegative | 101 | 7.45% | 3.01% | 7.32% | 5.09% | +2.23 pp | +1.6209 |

Positive gain means the original passage increased the log probability of the entire reference answer, in nats per question. A shuffled passage may be irrelevant or still support the original answer. Removing the passage also changes prompt length.

## When the answer must change

Each of 139 equal-length pairs uses the same question with two passages that require different answers. Both correct requires exact generation under both assignments. Both preferred requires a higher probability for the correct answer than for the other answer on each passage. Ties fail. This second measure can reveal a preference even when the decoder generates neither answer. Some pairs share passages.

| Model | Seed | Both correct | Both preferred | Whole groups correct |
|---|---:|---:|---:|---:|
| nonneg_asym | 101 | 0/139 | 3/139 | 0/189 |
| nonneg_cp | 101 | 0/139 | 2/139 | 0/189 |
| true_transformer | 101 | 2/139 | 10/139 | 0/189 |
| semi_nonnegative | 101 | 1/139 | 6/139 | 0/189 |

Whole groups require every original assignment, including unequal lengths. Copying and template cues can also produce passage sensitivity. This supplementary validation probe does not determine eligibility to scale.

[Results and input hashes](results.json) · [Scoring](../../phase0_evidence.py) · [Passage matching](../../evidence_check.py)
