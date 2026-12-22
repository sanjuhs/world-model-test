# Positive language models · second study

Local validation snapshot at 2026-12-22T15:01:58+05:30. Measured 18 of 48 planned model checkpoints including nine starting models.

The original rows used 10M targets each. Replay repeats the same 10M training examples once in a new order. Fresh continues the same initial models through four waves of about 10M new targets. All three use the original 128-token context. Wider models and longer windows are independent pilots.

## What is training

- [mixed_101](mixed_101.log) · All four stages verified against mixed64 C 101
- [mixed_202](mixed_202.log) · All four stages verified against mixed64 C 202
- [mixed_303](mixed_303.log) · All four stages verified against mixed64 C 303
- [width128](width128.log) · paired signed {64: {'ppl': 50.591700609800114, 'prose_ppl': 16.61582247576049, 'accuracy': 0.4486555518350374, 'targets': 256834, 'prose': 102573
- [replay_C](replay_C.log) · replay C 101 saved validation metrics
- [replay_signed](replay_signed.log) · replay signed 101 saved validation metrics
- [replay_tied_B](replay_tied_B.log) · Complete Tue Dec 22 13:12:51 IST 2026
- [fresh_C](fresh_C.log) · C_101_s7 800 / 6295 targets 1244629 tok/s 13625 val slice CE 4.968 silent [0, 0, 0, 0, 0, 0, 0, 0]
- [fresh_signed](fresh_signed.log) · signed_101_s7 1600 / 6295 targets 2517527 tok/s 15661 val slice CE 4.837 silent [0, 0, 0, 0, 0, 0, 0, 0]
- [fresh_tied_B](fresh_tied_B.log) · fresh tied_B 101 saved validation metrics
- [windows](windows.log) · tied_B {'arm': 'tied_B', 'seed': 101, 'origin': '7650957cf7a74fbbfee7a8dcd729ef02cca498bb6d4e1b69fbfc8e6e6b19e563', 'inputs': 'a60f1a8d3389da4a8e

## Frozen comparisons

Each value is a mean over available seeds. One-seed numbers are provisional. PPL is perplexity, lower is better. Old and new story columns use different validation stories. Compare down each column. The 8-token gain measures earlier-prefix help for 45,429 matched v1 positions, mostly exercise text. Higher is better.

| Branch | Model | Targets | Seeds | V1 PPL | V1 story PPL | V2 story PPL | 8-token gain |
|---|---|---:|---:|---:|---:|---:|---:|
| original | C | 10M | 3 | 83.30 | 39.51 | 52.05 | +0.00333 |
| original | signed | 10M | 3 | 52.19 | 16.85 | 22.15 | +0.17888 |
| original | tied_B | 10M | 3 | 73.78 | 39.20 | 51.88 | +0.00982 |
| fresh | C | 20M | 1 | 112.18 | 32.23 | 38.79 | +0.00110 |
| fresh | signed | 20M | 1 | 91.34 | 13.99 | 16.23 | +0.12909 |
| fresh | tied_B | 20M | 1 | 91.94 | 31.25 | 37.74 | +0.01169 |
| replay | C | 20M | 1 | 92.73 | 41.21 | 53.28 | +0.00317 |
| replay | signed | 20M | 1 | 75.81 | 15.41 | 19.82 | +0.22933 |
| replay | tied_B | 20M | 1 | 91.89 | 41.08 | 54.12 | +0.04531 |
| fresh | C | 30M | 1 | 125.37 | 29.60 | 35.12 | +0.00084 |
| fresh | signed | 30M | 1 | 98.58 | 12.57 | 14.25 | +0.13845 |
| fresh | tied_B | 30M | 1 | 101.85 | 28.53 | 33.71 | +0.01380 |

Compare each constrained model with signed at the same budget and also with signed at 10M. Reaching the latter is a lower bar. No threshold establishes readability. A difference that disappears on new scenes is weak evidence.

[Individual records and completions](metrics/) · [Context probe](../context_v2/README.md) · [Ownership and distance](distance/README.md) · [Original held-out comparison](mixed_exam/README.md) · [Corpus](../../../corpus_v2/README.md)

## Story continuations

Fixed prompts and greedy decoding. All three seeds are saved in the metrics folder. Below is seed 101 for each model, with the prompt included.

### signed · original · 10M

> Once upon a time, there was a little girl named Lily. She had a big, red ball that she loved to play with her toys. One day, she saw a big ball in the park. Lily wanted to play with the ball. She asked her

> Betty hid the sugar in a box. Her brother looked under the bed. Then he saw a big tree. The tree was very excited. The bird said, "I can help you. I will help you." The bird said, "I can help you. I will help you." The bird said, "I can

> "Where is my ball?" asked Tom. The ball was so happy. The ball was a little girl. The girl said, "I can help you. I want to play with my ball." Tom and the ball was very happy. They played together and had lots of fun.

> The red dog ran into the kitchen. The dog was happy. The dog wanted to play with the dog. The dog said, "I can play with the dog." The dog said, "I have a lot of water." The dog said, "I can play with the

### signed · fresh · 20M

> Once upon a time, there was a little girl named Lily. She had a big, soft, red ball. Lily loved to play with her ball. One day, Lily went to the park to play. She saw a big tree with a ball. Lily

> Betty hid the sugar in a box. Her brother looked under the bed. Then he saw something in the box. He wanted to see what was inside. He picked it up and went to the box. He found a big box with a big box. He was so happy. He played with the box and had a fun

> "Where is my ball?" asked Tom. Tom chose the ball. The ball is the ball. The ball is in the red basket. Tom chose the ball. Tom chose the ball. Tom chose the ball. Tom chose the ball. Tom chose the

> The red dog ran into the kitchen. Ivan left the object at the garden. The jar is a flower.

### signed · fresh · 30M

> Once upon a time, there was a little girl named Lily. She loved to play with her toys. One day, she found a big box in her room. She was very happy. Lily wanted to play with her toys, so she started to play with

> Betty hid the sugar in a box. Her brother looked under the bed. Then he saw a big tree. He was very happy. He wanted to see what was inside. He asked his mom if he could see the tree. He said yes, but he was not scared. He wanted to help his mom. He said

> "Where is my ball?" asked Tom. A bell can put a button in the backpack. A bell can hold the button.

> The red dog ran into the kitchen. Max wagged the bag with a bag.
> Q: Who picked up the button?
> A: Max.

### signed · replay · 20M

> Once upon a time, there was a little girl named Lily. She had a big, red ball that she loved to play with her ball. One day, she went to the park to play with her ball. Lily was very happy and wanted to play with

> Betty hid the sugar in a box. Her brother looked under the bed. Then he saw a big tree. He wanted to go on a trip. He looked around and saw a big tree. He was so happy! He ran to the tree and started to play with the tree. He ran to the tree and saw a

> "Where is my ball?" asked Tom. The ball was very happy. The ball was very happy. It was a good friend. The ball was very happy. They played together every day. One day, Tom and the ball went to the park to play with. They were very

> The red dog ran into the kitchen. The dog was happy. The dog liked to play with the dog. The dog was happy. The dog was happy. The dog was happy. The dog was happy. The dog was happy. The dog was happy. The dog was happy

### C · original · 10M

> Once upon a time, there was a little girl named Sue. She loved to play with her friends. One day, the bird named Sue. She had a big tree. She had a big tree. She had a big tree. She had a big tree

> Betty hid the sugar in a box. Her brother looked under the bed. Then he found a small house. The cat was very happy. The cat was very happy. The cat was very happy. The cat was very happy. The cat was very happy. The cat was very happy. The cat was very happy. The

> "Where is my ball?" asked Tom.

> The red dog ran into the kitchen. The fork is a big tree and a big tree and then gets 4 more.
> Q: How many tokens are left?
> A: 42.

### C · fresh · 20M

> Once upon a time, there was a little girl named Lily. She liked to play with the big tree. She was very happy. She wanted to play a big tree. She was very happy. She was very happy. She was very happy. She was

> Betty hid the sugar in a box. Her brother looked under the bed. Then he was very happy. He wanted to play with the ball. He wanted to play a walk. He saw a big tree and wanted to play with the ball. He was very happy. He wanted to play with the ball. He was very

> "Where is my ball?" asked Tom. A leaf day. A little dog wagged its tail.
> Q: What did the cards?
> A: The tree is higher on the page.

> The red dog ran into the kitchen. The otherose jobs. The sun came out from behind a cloud.
> Q: What did the cards?
> A: The backpack.

### C · fresh · 30M

> Once upon a time, there was a little girl named Lily. She loved to play with his friends. One day, the bird saw a big tree. The bird was very happy. She wanted to play with the ball. She was very happy. She was

> Betty hid the sugar in a box. Her brother looked under the bed. Then he was not a big, red ball. He wanted to play with the ball. He wanted to play with the ball. He wanted to play with the ball. He was very happy. He wanted to play with the ball. He was very

> "Where is my ball?" asked Tom.

> The red dog ran into the kitchen. The children had picked out presents. The button was moved to the black box by the book. The children smiled at each other.
> Q: Who wanted to remember the way home.

### C · replay · 20M

> Once upon a time, there was a little girl named Lily. She had a big tree. She had a big tree. She had a big tree. She had a big tree. She had a big tree and had a big tree. She had a big

> Betty hid the sugar in a box. Her brother looked under the bed. Then he went to the park. The bird was very happy. The bird was very happy. The bird was very happy. The bird was very happy. The bird was very happy. The bird was very happy. The bird was very happy. The

> "Where is my ball?" asked Tom. The bird was very happy. The bird was very happy. The bird was very happy. The bird was very happy. The bird was very happy. The bird was very happy. The bird was very happy. The bird was very happy.

> The red dog ran into the kitchen. The bird was very happy. The bird was very happy. The bird was very happy. The bird was very happy. The bird was very happy. The bird was very happy. The bird was very happy. The bird was very happy.

### tied_B · original · 10M

> Once upon a time, there was a little girl named Lily. She loved to play with her mom. She was very happy. She had a big tree. She had a big tree. She had a big tree. She had a big tree. She was

> Betty hid the sugar in a box. Her brother looked under the bed. Then he saw the ball and said, "I want the ball and said, "In the ball and said, "I changed my mind. I want the ball and you have your toy car.

> "Where is my ball?" asked Tom. "Yes"?
> Q: Which item belongs to Where is now?
> A: west.

> The red dog ran into the kitchen. Then, Amy gets a card about the bell.
> Q: Does
> A: yes.

### tied_B · fresh · 20M

> Once upon a time, there was a little girl named Lily. She loved to play with her mom. She was very happy. She was very happy. She was very happy. She was very happy. She was very happy. She was very happy. She

> Betty hid the sugar in a box. Her brother looked under the bed. Then he was a big tree. The tree was very happy. The little girl was very happy.
> Q: Where was the ball?
> A: The tree was very happy.

> "Where is my ball?" asked Tom. Tom said, "I want to play in? The ball was in the box.
> Q: Where did the box?
> A: The box held the ball.

> The red dog ran into the kitchen. The dog was in a kitchen, and the sun. The dog was in the park. The dog was in the park. The dog was very happy.
> Q: What was in the park.

### tied_B · fresh · 30M

> Once upon a time, there was a little girl named Lily. She loved to play with her friends. One day, Lily was playing in the park. She was very happy. She was very happy. She was very happy. She was very happy. She

> Betty hid the sugar in a box. Her brother looked under the bed. Then he was a big, big, and the ball. The ball was very happy. The dog was very happy. The dog was very happy.
> Q: Who wanted to play with the ball.

> "Where is my ball?" asked Tom. "Can I use? I use?

> The red dog ran into the kitchen. The dog wasg in the box. The dog was in the box. The dog was very happy.
> Q: What was in the box?
> A: The dog was very happy.

### tied_B · replay · 20M

> Once upon a time, there was a little girl named Lily. She loved to play with her mom. She was very happy. One day, she was very happy. She was very happy. She was very happy. She was very happy. She was very

> Betty hid the sugar in a box. Her brother looked under the bed. Then he saw the tree. The tree was very sad.
> Q: Which label's mom said, "I want the tree and said, "In the tree and said, "I changed my mind.

> "Where is my ball?" asked Tom. "crorter than

> The red dog ran into the kitchen. The ball was not in the bag. The cat was very happy.
> Q: Where was in the park.

