# Greedy completions on four fixed prompts

Every main model receives the same four prompts as the earlier monitor. Each completion ends at the end marker or after 48 new tokens. The prompt is displayed once above each set. These unfiltered samples illustrate repetition and coherence. They have no weight in the gate.

## Once upon a time

**Semi 101** · 48-token limit

```text
Once upon a time, there was a little girl named Lily. She loved to play with her friends. One day, Lily went to the park to play. She saw a big tree with a big tree. Lily wanted to play with the tree. She ran
```

**Signed ReLU 101** · 48-token limit

```text
Once upon a time, there was a little girl named Lily. She had a big, red ball. She loved to play with her ball. One day, she found a big ball. She wanted to play with it. Lily went to the park with her
```

**Transformer 101** · 48-token limit

```text
Once upon a time, there was a little girl named Lily. She had a big, red ball. Lily loved to play with her ball. One day, Lily went to the park to play. She saw a big ball with a ball. Lily wanted to
```

**Semi 202** · 48-token limit

```text
Once upon a time, there was a little girl named Lily. She had a big, red ball. Lily loved to play with her ball. One day, Lily went to the park to play. She saw a big tree with a big, red ball.
```

**Signed ReLU 202** · 48-token limit

```text
Once upon a time, there was a little girl named Lily. She had a big, red ball. Lily loved to play with her ball. One day, Lily went to the park to play. She saw a big tree with a big ball. Lily wanted
```

**Transformer 202** · 48-token limit

```text
Once upon a time, there was a little girl named Lily. She had a big, soft bed. Lily loved to play with her toys. One day, Lily found a big, soft bed. She wanted to play with it. Lily went to the room
```

**Semi 303** · 48-token limit

```text
Once upon a time, there was a little girl named Lily. She loved to play with her friends. One day, she went to the park with her friends. They played together all day. At the park, Lily saw a big tree. She wanted to
```

**Signed ReLU 303** · 48-token limit

```text
Once upon a time, there was a little girl named Lily. She had a big, red ball. Lily loved to play with her ball. One day, Lily went to the park with her ball. At the park, Lily saw a big tree. She
```

**Transformer 303** · 48-token limit

```text
Once upon a time, there was a little girl named Lily. She loved to play with her friends. One day, she found a big, red ball. She wanted to play with it. Lily went to her friend, Tom. Lily asked, "Can
```

## Betty hid the sugar in a box. Her brother looked under the bed. Then he

**Semi 101** · 48-token limit

```text
Betty hid the sugar in a box. Her brother looked under the bed. Then he got a big, red box. He was very happy. He took the box to the park. He took it to the box and started to play with it. He was very happy. He played with the toys and had lots of fun
```

**Signed ReLU 101** · 48-token limit

```text
Betty hid the sugar in a box. Her brother looked under the bed. Then he saw a big box. He wanted to see what was inside. He tried to open the box, but it was too late. He tried to get the box, but it was too late. He tried to get the box. He tried
```

**Transformer 101** · 48-token limit

```text
Betty hid the sugar in a box. Her brother looked under the bed. Then he saw a big tree with a big tree. The tree was very happy. It was a big, red ball. The ball was very happy. The ball was not a big, scary cat. The cat was sad. The cat wanted to
```

**Semi 202** · 48-token limit

```text
Betty hid the sugar in a box. Her brother looked under the bed. Then he saw a big box. He wanted to play with it. He ran to the store and saw a big, red box. He put the toys in the box and put it on the box. He was very happy. He played with the
```

**Signed ReLU 202** · 48-token limit

```text
Betty hid the sugar in a box. Her brother looked under the bed. Then he saw a big box. He was so excited to see what was inside. He picked up the box and put it in the box. He was so happy to see the box. He put the box in his box and went home. He
```

**Transformer 202** · 48-token limit

```text
Betty hid the sugar in a box. Her brother looked under the bed. Then he saw a big tree. He wanted to help. He asked his mom, "Can you help me find a big, little bird?" His mom said, "Yes, you can help me." So, the bird started to help. He
```

**Semi 303** · 48-token limit

```text
Betty hid the sugar in a box. Her brother looked under the bed. Then he saw a big box in the box. It was a big box. It was a big, red box. It was a big, red box. It was a big, red box. It was a big, red box. It was
```

**Signed ReLU 303** · 48-token limit

```text
Betty hid the sugar in a box. Her brother looked under the bed. Then he found a big, red ball. He was very happy. He put the ball in the box. He put the ball in the box. He put it on his head and went to play. He put it on his head and went to
```

**Transformer 303** · 48-token limit

```text
Betty hid the sugar in a box. Her brother looked under the bed. Then he went to the park to play. He saw a big, friendly dog. The dog was very happy. He said, "Thank you, Mom!" The dog said, "Yes, I want to play with the dog." They played and
```

## "Where is my ball?" asked Tom.

**Semi 101** · 48-token limit

```text
"Where is my ball?" asked Tom. He said, "I will teach you a dance." Tom said, "I want to play with you, Tom." They played together and had lots of fun. They were very happy. They played together every day. They were very happy
```

**Signed ReLU 101** · ended

```text
"Where is my ball?" asked Tom. He said, "I will have muffins." "I like cookies," Tom said.
Q: Who asked for peas?
A: Tom.
```

**Transformer 101** · ended

```text
"Where is my ball?" asked Tom. Tom borrows it and pass me to Tom.
Q: Who wanted to find the ball?
A: Tom.
```

**Semi 202** · ended

```text
"Where is my ball?" asked Tom. I can make a snack. I can make a snack with the ball. Which one has a stool that is another clip.
```

**Signed ReLU 202** · ended

```text
"Where is my ball?" asked Tom. A ball can hold the ball. A ball is on the bench.
```

**Transformer 202** · ended

```text
"Where is my ball?" asked Tom. Tom Max says, "I will hide in the room.
Q: Whoves the ball?
A: Tom.
```

**Semi 303** · 48-token limit

```text
"Where is my ball?" asked Tom. His ball was to hide and seek. Tom was very happy. He wanted to show his friend, a little girl named Sue. They played together in the park. They had a lot of fun. They were very happy. They played together
```

**Signed ReLU 303** · ended

```text
"Where is my ball?" asked Tom. Tom said, "I choose lemons." "I like dates," Tom said. Tom said, "I will have lemons." A red dog ran past the window.
Q: What did Tom want?
A: rolls.
```

**Transformer 303** · 48-token limit

```text
"Where is my ball?" asked Tom. Tom puts it a toy car with the ball. Tom puts the ball and the ball on the bench. Tom puts the ball in the box. Tom puts the ball in the box. Tom puts the ball in the box. Tom puts the
```

## The red dog ran into the kitchen.

**Semi 101** · 48-token limit

```text
The red dog ran into the kitchen. The red bin was taken to the kitchen. The red bin was left at the kitchen. The red bin arrived at the kitchen. The red bin holds the spoon. The red bin holds the spoon.
```

**Signed ReLU 101** · ended

```text
The red dog ran into the kitchen. The red goes were put. The spoon was in the basket. The dog was happy. The dog wagged its tail.
Q: What was in the dog?
A: The spoon.
```

**Transformer 101** · ended

```text
The red dog ran into the kitchen. The green bag holds a shell. The red bag holds a ring. The black bag holds the bell. What is in the purple bag? The shell.
```

**Semi 202** · 48-token limit

```text
The red dog ran into the kitchen. The dog was very happy. The dog was very happy. The dog did not want to go home. The dog did not want to go home. The dog did not want to go home. The dog did not want to be friends.
```

**Signed ReLU 202** · ended

```text
The red dog ran into the kitchen. The dog wagged its tail. The dog wagged its tail.
Q: Where did the dog end up?
A: The park.
```

**Transformer 202** · 48-token limit

```text
The red dog ran into the kitchen. The dog was in the kitchen. The dog was in the kitchen. The dog was in the kitchen. The dog was happy. The dog was in the kitchen. The dog was in the kitchen. The dog was in the kitchen. The
```

**Semi 303** · ended

```text
The red dog ran into the kitchen. Nate took the spoon from the lake. Nell ran to the lake.
Q: Where was the spoon?
A: The lake.
```

**Signed ReLU 303** · 48-token limit

```text
The red dog ran into the kitchen. The spoon was in the kitchen. The spoon was in the kitchen. The spoon was in the kitchen. The spoon was in the kitchen. The spoon was in the kitchen. The spoon saw the spoon. The spoon was in the kitchen.
```

**Transformer 303** · 48-token limit

```text
The red dog ran into the kitchen. The dog was in the kitchen. The dog was happy. The dog did not know what to do. The dog did not know what to do. The dog did not know what to do. The dog did not want to play with the
```
