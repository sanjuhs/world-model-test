# The shuffled Tied B comparison

One frozen eight-layer checkpoint per seed. The v1 exam has appeared in previous reports. Treat this follow-up as exploratory. Each mean averages per-run perplexity on the same 257,515 targets, including 102,750 story targets. Lower is better. All neural runs saw the same original 10,001,748 training targets once.

| Schedule | Model | Runs | All | Story | Exercises |
|---|---|---:|---:|---:|---:|
| baseline | previous-token | 1 | 62.070 | 40.821 | 81.981 |
| growing64 | C | 3 | 76.215 | 42.984 | 111.526 |
| mixed64 | C | 3 | 69.707 | 37.055 | 106.425 |
| mixed64 | signed | 3 | 41.406 | 16.028 | 77.773 |
| tied64 | tied_B | 3 | 85.475 | 43.241 | 134.469 |
| mixed_tied64 | tied_B | 3 | 62.168 | 36.724 | 88.185 |

## Greedy continuations from all three seeds

Each excerpt includes its prompt. Decoding stops after 48 new tokens or the end marker. No sample was filtered.

### Seed 101

> Once upon a time, there was a little girl named Lily. She loved to play with her mom. She was very happy. She had a big tree. She had a big tree. She had a big tree. She had a big tree. She was

> Betty hid the sugar in a box. Her brother looked under the bed. Then he saw the ball and said, "I want the ball and said, "In the ball and said, "I changed my mind. I want the ball and you have your toy car.

> The little red dog ran into the kitchen. The cat was very happy. The cat was very happy.
> Q: Which friend is tallest.

> "Where is my ball?" asked Tom. "Yes"?
> Q: Which item belongs to Where is now?
> A: west.

### Seed 202

> Once upon a time, there was a little girl named Lily. She loved to play with her mom. One day, she saw a big room. She was very happy. She was very happy. She was very happy. She was very happy. They had

> Betty hid the sugar in a box. Her brother looked under the bed. Then he was very happy.

> The little red dog ran into the kitchen. At the park, the park.
> Q: Who is a or Jay?
> A: Lily.

> "Where is my ball?" asked Tom.

### Seed 303

> Once upon a time, there was a little girl named Lily. She loved to play with her friends. She was very happy and said, "I will help you." They played together and said, "I want to play with the ball and said, "

> Betty hid the sugar in a box. Her brother looked under the bed. Then he was very happy.

> The little red dog ran into the kitchen. The rule says to the park to the park. The bird was very happy. The bird said, "I can help you." The cat said, "I want to the park. The bird said, "I want the ball and

> "Where is my ball?" asked Tom. I want the ball."
> Q: What kind and said, "I changed my mind.

