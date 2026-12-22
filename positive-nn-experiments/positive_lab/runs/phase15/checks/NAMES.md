# Does the speaker name change the result?

This exploratory check was motivated by the control model. Of its 2,705 exact training families, 2,592 were speaker questions. The 35 speaker names in wave one each use a single leading-space token. The ten validation speaker names each require two to four. The original 24 validation families stay in the gate unchanged.

We hold the question and all other words fixed, consistently replacing the two names in the passage and expected answers. Each of 24 families receives four distinct name pairs, each mapped both ways. One pool uses names observed as speaker labels. The other pool uses 16 single-token names never used as exact wave-one QA answers. We reject exact training examples. Both new conditions reuse the same 24 underlying families. They are diagnostic variants, not independent validation families.

| Model | Name pool | Questions correct | Whole families | Both preferred | Preference reversed |
|---|---|---:|---:|---:|---:|
| baseline | original | 7/48 | 0/24 | 7/24 | 0/24 |
| baseline | other | 94/384 | 6/192 | 64/192 | 0/192 |
| baseline | familiar | 383/384 | 191/192 | 192/192 | 0/192 |
| answer | original | 19/48 | 3/24 | 3/24 | 0/24 |
| answer | other | 76/384 | 7/192 | 96/192 | 0/192 |
| answer | familiar | 384/384 | 192/192 | 192/192 | 0/192 |
| contrast | original | 0/48 | 0/24 | 0/24 | 6/24 |
| contrast | other | 33/384 | 0/192 | 101/192 | 0/192 |
| contrast | familiar | 361/384 | 171/192 | 192/192 | 0/192 |

Original means unchanged validation. Other means a single-token name absent from QA targets. Familiar means a training speaker name. A difference between the two single-token conditions implicates more than segmentation alone. Token frequency and contextual familiarity still differ. Speaker questions can also use the form of the request as a shortcut.

[Code and name pools](../../../phase15_names.py) · [Baseline](names_baseline.json) · [Answer](names_answer.json) · [Contrast](names_contrast.json)
