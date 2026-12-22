# Who kept what as the gap grows?

Development only. Each length uses the same 96 random scenes. Two people each keep one object. Swap the objects, then ask about each person in each version. Every candidate is a single token. The pair preserves the word counts, length and last eight tokens. No training on these prompts.

Choice compares the two candidate logits. A tie fails. Pair requires the correct choice before and after swapping. All four also requires both people. Next is unconstrained next-token accuracy. Distance counts intervening tokens from the relevant object. Numbers are means over available seeds. Longer gaps also introduce content and changes of position.

| Group | Model | Seeds | Distance | Choice | Pair | All four | Next |
|---|---|---:|---:|---:|---:|---:|---:|
| mixed64 | C | 3 | 12–17 | 49.91% | 0.00% | 0.00% | 1.91% |
| mixed64 | C | 3 | 28–44 | 50.00% | 0.17% | 0.00% | 1.30% |
| mixed64 | C | 3 | 56–75 | 49.91% | 0.00% | 0.00% | 0.69% |
| mixed64 | C | 3 | 84–102 | 50.09% | 0.17% | 0.00% | 0.17% |
| mixed64 | signed | 3 | 12–17 | 49.74% | 5.03% | 0.00% | 14.84% |
| mixed64 | signed | 3 | 28–44 | 49.91% | 2.78% | 0.00% | 2.17% |
| mixed64 | signed | 3 | 56–75 | 50.00% | 2.43% | 0.00% | 0.09% |
| mixed64 | signed | 3 | 84–102 | 50.00% | 2.08% | 0.00% | 0.00% |
| tied64 | tied_B | 3 | 12–17 | 50.00% | 1.39% | 0.00% | 0.52% |
| tied64 | tied_B | 3 | 28–44 | 50.09% | 1.22% | 0.00% | 0.78% |
| tied64 | tied_B | 3 | 56–75 | 49.83% | 0.52% | 0.00% | 0.26% |
| tied64 | tied_B | 3 | 84–102 | 50.00% | 0.00% | 0.00% | 0.00% |
| tied64 | tied_signed | 3 | 12–17 | 49.91% | 3.47% | 0.00% | 5.38% |
| tied64 | tied_signed | 3 | 28–44 | 49.91% | 4.34% | 0.00% | 3.04% |
| tied64 | tied_signed | 3 | 56–75 | 50.35% | 2.95% | 0.00% | 1.65% |
| tied64 | tied_signed | 3 | 84–102 | 50.09% | 0.87% | 0.00% | 0.69% |
| mixed_tied64 | tied_B | 3 | 12–17 | 50.09% | 0.69% | 0.00% | 1.04% |
| mixed_tied64 | tied_B | 3 | 28–44 | 50.00% | 0.52% | 0.00% | 2.17% |
| mixed_tied64 | tied_B | 3 | 56–75 | 50.00% | 0.00% | 0.00% | 2.52% |
| mixed_tied64 | tied_B | 3 | 84–102 | 50.00% | 0.00% | 0.00% | 1.91% |
| replay_20M | signed | 1 | 12–17 | 49.48% | 0.00% | 0.00% | 34.64% |
| replay_20M | signed | 1 | 28–44 | 49.74% | 3.12% | 0.00% | 9.90% |
| replay_20M | signed | 1 | 56–75 | 50.52% | 3.12% | 0.00% | 0.52% |
| replay_20M | signed | 1 | 84–102 | 49.48% | 0.00% | 0.00% | 0.00% |
| replay_20M | C | 1 | 12–17 | 50.00% | 0.00% | 0.00% | 0.00% |
| replay_20M | C | 1 | 28–44 | 50.26% | 0.52% | 0.00% | 1.04% |
| replay_20M | C | 1 | 56–75 | 49.74% | 0.00% | 0.00% | 0.00% |
| replay_20M | C | 1 | 84–102 | 50.00% | 0.00% | 0.00% | 0.00% |
| replay_20M | tied_B | 1 | 12–17 | 50.00% | 1.56% | 0.00% | 0.00% |
| replay_20M | tied_B | 1 | 28–44 | 50.00% | 1.56% | 0.00% | 2.08% |
| replay_20M | tied_B | 1 | 56–75 | 50.00% | 0.52% | 0.00% | 0.26% |
| replay_20M | tied_B | 1 | 84–102 | 49.74% | 0.52% | 0.00% | 1.04% |
| fresh_20M | signed | 1 | 12–17 | 50.26% | 0.52% | 0.00% | 0.00% |
| fresh_20M | signed | 1 | 28–44 | 49.74% | 0.52% | 0.00% | 0.00% |
| fresh_20M | signed | 1 | 56–75 | 50.00% | 1.04% | 0.00% | 0.00% |
| fresh_20M | signed | 1 | 84–102 | 50.00% | 0.52% | 0.00% | 0.00% |
| fresh_30M | signed | 1 | 12–17 | 50.00% | 0.52% | 0.00% | 0.00% |
| fresh_30M | signed | 1 | 28–44 | 49.74% | 0.00% | 0.00% | 0.00% |
| fresh_30M | signed | 1 | 56–75 | 50.26% | 1.04% | 0.00% | 0.00% |
| fresh_30M | signed | 1 | 84–102 | 50.00% | 0.00% | 0.00% | 0.00% |
| fresh_20M | C | 1 | 12–17 | 49.74% | 0.00% | 0.00% | 0.00% |
| fresh_20M | C | 1 | 28–44 | 50.00% | 0.00% | 0.00% | 0.00% |
| fresh_20M | C | 1 | 56–75 | 50.00% | 0.00% | 0.00% | 0.00% |
| fresh_20M | C | 1 | 84–102 | 50.00% | 0.00% | 0.00% | 0.00% |
| fresh_30M | C | 1 | 12–17 | 50.26% | 0.52% | 0.00% | 0.00% |
| fresh_30M | C | 1 | 28–44 | 50.00% | 0.00% | 0.00% | 0.00% |
| fresh_30M | C | 1 | 56–75 | 50.00% | 0.00% | 0.00% | 0.00% |
| fresh_30M | C | 1 | 84–102 | 50.00% | 0.00% | 0.00% | 0.00% |
| fresh_20M | tied_B | 1 | 12–17 | 50.00% | 0.00% | 0.00% | 0.00% |
| fresh_20M | tied_B | 1 | 28–44 | 50.26% | 1.04% | 0.00% | 0.00% |
| fresh_20M | tied_B | 1 | 56–75 | 50.00% | 0.00% | 0.00% | 0.00% |
| fresh_20M | tied_B | 1 | 84–102 | 49.74% | 0.00% | 0.00% | 0.00% |
| fresh_30M | tied_B | 1 | 12–17 | 50.00% | 0.00% | 0.00% | 0.00% |
| fresh_30M | tied_B | 1 | 28–44 | 50.00% | 0.52% | 0.00% | 0.00% |
| fresh_30M | tied_B | 1 | 56–75 | 50.00% | 0.00% | 0.00% | 0.00% |
| fresh_30M | tied_B | 1 | 84–102 | 50.00% | 0.00% | 0.00% | 0.00% |
