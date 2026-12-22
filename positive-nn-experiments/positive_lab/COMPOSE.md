# Can the network learn to combine the person and the action?

In [the earlier check](runs/action/README.md) the model learned one item per person. Ask about two items handled by the same person and it could ignore the verb. This follow-up tests two possible explanations. The earlier data allowed a shortcut, and the final query was built from the name alone. This protocol was set before fitting the new models.

## What varies

Train the [sentence memory](scope.py) from scratch, with shared word keys and separate content and output embeddings. Give the model two fields, the full story and the question. Only story words can receive attention. A period begins a new sentence. No facts, object locations or action labels are passed to the network. These structural choices are tailored to this task.

- **Final word** uses the last query word, always a name. This negative control cannot distinguish actions on the same person.
- **All words** uses the normalized sum of the question key vectors weighted by their learned context strengths. The same weights address the story. This encodes a bag of words and cannot represent question word order.
- **Unique** gives each of four people one fact. One could answer by looking at the name alone.
- **Repeated** gives each of two people both actions. The matching name and action together identify the item.
- Repeat all four combinations with positive and signed vectors, identical dimensions, projection norms and training schedules. The positive network preserves nonnegative floating values throughout inference. The two signs also differ in initialization.

Each of the 40 runs uses one of five fresh seeds (461, 479, 491, 503, 521). The paired [generator](ACTION_PAIRS.md) keeps the objects, order, actions, question and answer fixed and the overall name-action frequencies identical. Each learner sees 69,120 examples once, batches of 64, width 48, AdamW with learning rate 0.007 and weight decay 0.001, gradient clipping at 1, parameter projection at each step. No checkpoint selection. Open the test stream only after every checkpoint has been saved and checked.

## Decision rule

For the **positive all-words model**, compare repeated versus unique training on the 400 novel four-fact scenes. Each scene includes one actor-action combination excluded from all training. Count a success only when the model gives all four answers in both clause orders. Report all seeds. Repeatability requires at least 90% complete scenes for at least four seeds. A training advantage requires improvement on four or more seeds and positive median paired gain. High accuracy in both streams would give no evidence of a need for repeated assignments.

Secondary checks include the held pair alone, all the other questions, a rephrased cue, a six-fact extrapolation and matched familiar cases. On the main test remove the final name or keep it alone. Inspect whether both words are necessary. Evaluate initialization too. This test asks whether supervised associative retrieval can handle recombination of familiar words. An explicit query field, one answer word, restricted syntax and a small vocabulary make it much simpler than language modeling.
