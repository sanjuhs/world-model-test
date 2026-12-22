# Where does gradient clipping occur?

This audit replays the first 250 updates in each block of 1,000, starting from the same initialization or saved optimizer state. Each replay ends with an exact match on the original loss, cross-entropy and gradient norm. Replays never contribute weights to a model. These 1,750 observations per arm are a systematic sample. Counts use pre-clipping norm above 1.

| Arm | Batch | Steps | Above 1 | Rate | Median norm | Median multiplier |
|---|---|---:|---:|---:|---:|---:|
| answer | All | 1750 | 803 | 45.9% | 0.960 | 1.000 |
| answer | QA present | 711 | 622 | 87.5% | 1.303 | 0.768 |
| answer | No QA | 1039 | 181 | 17.4% | 0.866 | 1.000 |
| contrast | All | 1750 | 765 | 43.7% | 0.892 | 1.000 |
| contrast | QA present | 711 | 649 | 91.3% | 1.604 | 0.623 |
| contrast | No QA | 1039 | 116 | 11.2% | 0.789 | 1.000 |

Global norm clipping scales the entire gradient of a minibatch together. These observations cannot establish the effect on the AdamW update or isolate the effect of answer weighting from the different types of text in QA-heavy minibatches.

[Answer data](clip_answer.json) · [Contrast data](clip_contrast.json) · [Replay](../../../phase15_clip.py)
