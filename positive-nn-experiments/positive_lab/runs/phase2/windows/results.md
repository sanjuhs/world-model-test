# Does the extra text help?

The same 403 late validation targets in 77 stories are scored in every condition. Each row compares matched training updates from one starting model. Positive numbers favor 256 tokens, in nats saved per predicted token. Brackets give the paired whole-story bootstrap interval. Each seed sees the same stories.

The first column compares both training and inference at the two lengths. The second limits inference to 128 or supplies the longer prefix to the same 256-trained checkpoint. The last keeps input length fixed and replaces only the older words. A gain against this control is stronger evidence that content matters.

| Model | Seed | Deployment | Same model | Real vs unrelated prefix |
|---|---:|---:|---:|---:|
| C | 101 | -0.0090 [-0.0291, +0.0092] | -0.0060 [-0.0272, +0.0141] | +0.0051 [-0.0151, +0.0237] |
| C | 202 | -0.0071 [-0.0178, +0.0026] | -0.0008 [-0.0131, +0.0114] | +0.0023 [-0.0087, +0.0126] |
| C | 303 | -0.0001 [-0.0210, +0.0197] | +0.0118 [-0.0122, +0.0341] | -0.0054 [-0.0215, +0.0090] |
| signed | 101 | -0.0243 [-0.0559, +0.0066] | +0.0019 [-0.0336, +0.0384] | +0.0164 [-0.0230, +0.0476] |
| signed | 202 | +0.0239 [-0.0147, +0.0620] | +0.0486 [+0.0047, +0.0931] | +0.0463 [+0.0030, +0.0809] |
| signed | 303 | +0.0601 [+0.0238, +0.0980] | +0.0398 [+0.0003, +0.0823] | +0.0658 [+0.0264, +0.1091] |
| tied_B | 101 | +0.2145 [+0.1575, +0.2725] | +0.0541 [+0.0289, +0.0847] | +0.0064 [-0.0043, +0.0156] |
| tied_B | 202 | +0.0028 [-0.0093, +0.0159] | +0.0038 [-0.0073, +0.0153] | +0.0130 [-0.0005, +0.0260] |
| tied_B | 303 | -0.0108 [-0.0399, +0.0143] | -0.0125 [-0.0414, +0.0115] | +0.0247 [+0.0067, +0.0420] |

Only 34 probes have all 256 positions. The others use as much history as is available. A longer input may restore the beginning-of-story marker. [Study design](README.md)
