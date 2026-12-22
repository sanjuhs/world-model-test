# Does the language model add information to a bigram?

The tied_B mixture improved scoring loss over the calibrated bigram on **3/3 seeds**. The mean change was **-0.19533 nats per token**. It beat both components on 3/3 seeds.

This is a separate predictor that requires stored training counts during inference. The frozen language models themselves are unchanged. The result concerns next-token prediction on reused validation data and cannot establish reasoning ability.

## Paired change in cross-entropy

Each seed column subtracts calibrated bigram loss from mixture loss on identical tokens. Negative values favor mixing. The last column compares with the calibrated LM alone. The tied_B comparison was primary and the other rows are secondary controls.

| LM | 101 | 202 | 303 | Mean | Lower / equal / higher | Mean vs LM |
|---|---:|---:|---:|---:|---:|---:|
| tied_B | -0.20862 | -0.17904 | -0.19835 | -0.19533 | 3 / 0 / 0 | -0.53245 |
| signed | -0.70350 | -0.71646 | -0.72013 | -0.71336 | 3 / 0 / 0 | -0.39459 |
| A | -0.18218 | -0.18548 | -0.23182 | -0.19983 | 3 / 0 / 0 | -0.54565 |
| B | -0.16487 | -0.18937 | -0.17287 | -0.17570 | 3 / 0 / 0 | -0.68751 |
| C | -0.25555 | -0.24937 | -0.25783 | -0.25425 | 3 / 0 / 0 | -0.50577 |
| tied_signed | -0.47746 | -0.56511 | -0.55062 | -0.53106 | 3 / 0 / 0 | -0.43578 |

## Overall and domain scores

Each row uses the same mixture weight for all domains. Each cell gives cross-entropy in nats per token, perplexity, and top-1 accuracy, in that order. Lower loss and perplexity are better. The LM-only row uses the same frozen temperature as its mixture. α is the probability weight assigned to the LM.

| Predictor | Seed | LM temperature | α | Overall CE / PPL / top 1 | Prose CE / PPL / top 1 | Exercise CE / PPL / top 1 |
|---|---:|---:|---:|---:|---:|---:|
| Bigram only | — | — | 0.00 | 4.0357 / 56.58 / 30.14% | 3.8360 / 46.34 / 26.72% | 4.1684 / 64.61 / 32.41% |
| tied_B alone | 101 | 1.5 | 1.00 | 4.2941 / 73.27 / 36.74% | 4.1094 / 60.91 / 33.14% | 4.4168 / 82.83 / 39.13% |
| tied_B + bigram | 101 | 1.5 | 0.40 | 3.8271 / 45.93 / 37.27% | 3.7625 / 43.05 / 32.00% | 3.8701 / 47.94 / 40.78% |
| tied_B alone | 202 | 1.5 | 1.00 | 4.3611 / 78.34 / 36.42% | 4.1059 / 60.70 / 33.40% | 4.5306 / 92.81 / 38.42% |
| tied_B + bigram | 202 | 1.5 | 0.40 | 3.8567 / 47.31 / 36.58% | 3.7682 / 43.30 / 31.51% | 3.9155 / 50.17 / 39.95% |
| tied_B alone | 303 | 1.25 | 1.00 | 4.4633 / 86.77 / 34.72% | 3.9185 / 50.32 / 32.87% | 4.8251 / 124.60 / 35.95% |
| tied_B + bigram | 303 | 1.25 | 0.40 | 3.8374 / 46.40 / 35.72% | 3.6719 / 39.33 / 32.00% | 3.9473 / 51.79 / 38.19% |
| signed alone | 101 | 1.25 | 1.00 | 3.7225 / 41.37 / 44.69% | 3.0528 / 21.17 / 42.81% | 4.1672 / 64.53 / 45.94% |
| signed + bigram | 101 | 1.25 | 0.70 | 3.3322 / 28.00 / 45.22% | 3.0706 / 21.56 / 43.22% | 3.5060 / 33.31 / 46.55% |
| signed alone | 202 | 1.25 | 1.00 | 3.7145 / 41.04 / 45.11% | 3.0200 / 20.49 / 44.10% | 4.1757 / 65.08 / 45.78% |
| signed + bigram | 202 | 1.25 | 0.70 | 3.3193 / 27.64 / 45.48% | 3.0400 / 20.91 / 43.80% | 3.5047 / 33.27 / 46.60% |
| signed alone | 303 | 1.25 | 1.00 | 3.7139 / 41.01 / 45.03% | 3.0268 / 20.63 / 43.42% | 4.1702 / 64.73 / 46.10% |
| signed + bigram | 303 | 1.25 | 0.70 | 3.3156 / 27.54 / 45.59% | 3.0461 / 21.03 / 43.79% | 3.4946 / 32.94 / 46.79% |
| A alone | 101 | 1.5 | 1.00 | 4.4168 / 82.83 / 35.38% | 4.2632 / 71.04 / 31.58% | 4.5188 / 91.73 / 37.90% |
| A + bigram | 101 | 1.5 | 0.35 | 3.8535 / 47.16 / 36.18% | 3.8028 / 44.83 / 30.77% | 3.8872 / 48.78 / 39.77% |
| A alone | 202 | 1.5 | 1.00 | 4.4061 / 81.95 / 35.36% | 4.1834 / 65.59 / 32.32% | 4.5540 / 95.01 / 37.37% |
| A + bigram | 202 | 1.5 | 0.35 | 3.8503 / 47.01 / 36.29% | 3.7833 / 43.96 / 31.07% | 3.8947 / 49.14 / 39.76% |
| A alone | 303 | 1.5 | 1.00 | 4.3217 / 75.32 / 37.09% | 4.0780 / 59.03 / 32.69% | 4.4836 / 88.55 / 40.01% |
| A + bigram | 303 | 1.5 | 0.45 | 3.8039 / 44.88 / 37.79% | 3.7431 / 42.23 / 32.06% | 3.8443 / 46.73 / 41.60% |
| B alone | 101 | 1.5 | 1.00 | 4.5312 / 92.87 / 34.73% | 4.3075 / 74.25 / 30.64% | 4.6798 / 107.75 / 37.45% |
| B + bigram | 101 | 1.5 | 0.35 | 3.8709 / 47.98 / 36.11% | 3.8115 / 45.22 / 30.35% | 3.9103 / 49.91 / 39.94% |
| B alone | 202 | 1.5 | 1.00 | 4.5165 / 91.52 / 35.18% | 4.2387 / 69.31 / 30.51% | 4.7011 / 110.07 / 38.27% |
| B + bigram | 202 | 1.5 | 0.40 | 3.8464 / 46.82 / 36.48% | 3.7970 / 44.57 / 31.03% | 3.8792 / 48.38 / 40.10% |
| B alone | 303 | 1.5 | 1.00 | 4.5948 / 98.97 / 34.26% | 4.2276 / 68.55 / 31.02% | 4.8388 / 126.31 / 36.42% |
| B + bigram | 303 | 1.5 | 0.35 | 3.8629 / 47.60 / 36.11% | 3.7794 / 43.79 / 30.82% | 3.9183 / 50.31 / 39.62% |
| C alone | 101 | 1.25 | 1.00 | 4.3222 / 75.36 / 36.44% | 3.9297 / 50.89 / 32.58% | 4.5829 / 97.80 / 38.99% |
| C + bigram | 101 | 1.25 | 0.45 | 3.7802 / 43.82 / 37.54% | 3.6639 / 39.01 / 33.09% | 3.8574 / 47.34 / 40.50% |
| C alone | 202 | 1.25 | 1.00 | 4.2730 / 71.73 / 36.35% | 3.9014 / 49.47 / 33.27% | 4.5197 / 91.81 / 38.39% |
| C + bigram | 202 | 1.25 | 0.45 | 3.7864 / 44.10 / 37.55% | 3.6547 / 38.66 / 33.64% | 3.8738 / 48.12 / 40.15% |
| C alone | 303 | 1.25 | 1.00 | 4.2666 / 71.28 / 36.33% | 3.9357 / 51.20 / 33.06% | 4.4863 / 88.79 / 38.50% |
| C + bigram | 303 | 1.25 | 0.50 | 3.7779 / 43.72 / 37.36% | 3.6724 / 39.35 / 33.21% | 3.8479 / 46.90 / 40.12% |
| tied_signed alone | 101 | 1.5 | 1.00 | 3.9366 / 51.25 / 41.79% | 3.5276 / 34.04 / 39.31% | 4.2083 / 67.24 / 43.43% |
| tied_signed + bigram | 101 | 1.5 | 0.60 | 3.5583 / 35.10 / 42.58% | 3.4641 / 31.95 / 39.00% | 3.6208 / 37.37 / 44.95% |
| tied_signed alone | 202 | 1.25 | 1.00 | 3.9388 / 51.36 / 42.13% | 3.3081 / 27.33 / 39.67% | 4.3577 / 78.08 / 43.77% |
| tied_signed + bigram | 202 | 1.25 | 0.65 | 3.4706 / 32.16 / 42.93% | 3.2773 / 26.50 / 39.47% | 3.5990 / 36.56 / 45.24% |
| tied_signed alone | 303 | 1.25 | 1.00 | 3.9459 / 51.72 / 41.50% | 3.3431 / 28.31 / 38.13% | 4.3462 / 77.19 / 43.75% |
| tied_signed + bigram | 303 | 1.25 | 0.65 | 3.4851 / 32.63 / 42.28% | 3.2963 / 27.01 / 38.85% | 3.6105 / 36.98 / 44.56% |

## Selection and checks

The previous calibration split provided 2,112 fitting records (128,931 tokens) and 2,113 scoring records (127,903 tokens, including 51,042 in prose and 76,861 in exercises). Exercises include prompts and answers.

The calibrated bigram temperature was 1.5. With both temperatures fixed, the fit calculation selected one arithmetic interpolation weight from 0 through 1 in steps of 0.05. It minimized pooled fitting loss, breaking ties toward the bigram. The scoring half was used only after selection.

Pure component losses reproduce the calibration controls within 0.000001 nats per token, with identical scoring top-1 counts. Every checkpoint passed the frozen-state check. There is no independent test claim or significance claim.

[Protocol](../../MIXTURE.md) · [Scores and fitting curves](scores.json) · [Previous calibration](../calibration/README.md)
