# Can the model answer the exact questions it trained on?

Evaluation only. Each checkpoint is frozen and scored on all 16,648 wave-one training families and all 306 disjoint validation families. Rows with a different number of variants count once per family. Training accuracy measures fit. Validation also changes the mix of tasks and their difficulty.

| Arm | Split | Exact answers | Exact families | Choice families | Easier exact families | Harder exact families |
|---|---|---:|---:|---:|---:|---:|
| baseline | training | 13,109/33,698 (38.90%) | 2,705/16,648 (16.25%) | 2,942/16,648 (17.67%) | 2,700/14,801 (18.24%) | 5/1,847 (0.27%) |
| baseline | validation | 77/636 (12.11%) | 0/306 (0.00%) | 18/306 (5.88%) | 0/212 (0.00%) | 0/94 (0.00%) |
| answer | training | 17,368/33,698 (51.54%) | 2,835/16,648 (17.03%) | 2,905/16,648 (17.45%) | 2,828/14,801 (19.11%) | 7/1,847 (0.38%) |
| answer | validation | 149/636 (23.43%) | 3/306 (0.98%) | 4/306 (1.31%) | 3/212 (1.42%) | 0/94 (0.00%) |
| contrast | training | 5,789/33,698 (17.18%) | 2,264/16,648 (13.60%) | 2,732/16,648 (16.41%) | 2,264/14,801 (15.30%) | 0/1,847 (0.00%) |
| contrast | validation | 9/636 (1.42%) | 0/306 (0.00%) | 1/306 (0.33%) | 0/212 (0.00%) | 0/94 (0.00%) |

Easier means source lessons 1–2. Harder means 3–4. All answers include punctuation and EOS. Choice compares the full conditional likelihood of the alternatives.

## Is the direction of the change useful?

For a two-way family, take the log odds of answer A versus B in passage A, subtract the same log odds in passage B and divide by two. A positive shift means the edited fact moved preference in the desired direction. A correct switch additionally requires the preferred answer to be correct on both versions. Even a tiny shift counts towards the sign statistic. None of these diagnostics changes the gate.

| Arm | Split | Two-way families | Correct switch | Reversed switch | Unchanged | Positive shift | Mean shift, nats |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | training | 16,447 | 2,942 | 303 | 13,202 | 58.2% | +0.90623 |
| baseline | validation | 294 | 18 | 9 | 267 | 55.1% | +0.04986 |
| answer | training | 16,447 | 2,905 | 219 | 13,323 | 60.0% | +1.47229 |
| answer | validation | 294 | 4 | 9 | 281 | 49.0% | +0.01565 |
| contrast | training | 16,447 | 2,732 | 100 | 13,615 | 60.2% | +1.24328 |
| contrast | validation | 294 | 1 | 9 | 284 | 46.9% | -0.02430 |

[Control](fit_baseline.json) · [Answer](fit_answer.json) · [Contrast](fit_contrast.json) · [Evaluation code](../../../phase15_fit_check.py)
