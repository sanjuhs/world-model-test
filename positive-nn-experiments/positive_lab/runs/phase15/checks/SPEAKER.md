# Does the model use the food in the question?

All 5,234 speaker training prompts ask about the food in a request. The speaker who declares a preference is never the correct answer on this task. The wording alone could identify the target role without matching the requested food.

For a follow-up on the [name experiment](NAMES.md), keep the paragraph fixed. Ask “Who wanted …?” once about the requested food and once about the other food. In the second sentence type we restrict the speaker to “I want”, “I will have” or “I would like”. Each case has two distinct foods and two distinct people. The second question tests a role absent from training. This is an exploratory distribution shift.

| Model | Names | Stories | Request correct | Other correct | Both correct | Requester repeated | Both preferred |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | original | 30 | 6 | 4 | 0 | 6 | 1 |
| baseline | other | 240 | 55 | 22 | 0 | 53 | 0 |
| baseline | familiar | 240 | 240 | 0 | 0 | 240 | 0 |
| answer | original | 30 | 12 | 7 | 0 | 11 | 0 |
| answer | other | 240 | 52 | 2 | 0 | 51 | 1 |
| answer | familiar | 240 | 240 | 0 | 0 | 240 | 0 |
| contrast | original | 30 | 0 | 0 | 0 | 0 | 0 |
| contrast | other | 240 | 21 | 6 | 0 | 21 | 1 |
| contrast | familiar | 240 | 230 | 0 | 0 | 230 | 0 |

Stories include both name assignments. The familiar and other pools repeat each underlying story with eight mappings. Both preferred uses candidate likelihoods. Other columns require greedy exact generation through EOS. Requester repeated means the model gave the requester’s name for both foods.

[Counts](speaker.json) · [Code](../../../phase15_speaker.py)
