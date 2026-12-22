# Where can we read an object category?

Exploratory protocol fixed before inspecting category scores from the networks. We already know that a simple vector of curriculum frequencies recovers 19 of 64 category labels. The purpose is to check a specific claim about the language models separately from the 9,052-parameter retrieval task.

## Fixed words and folds

These eight broad groups are human-readable choices for this diagnostic. Some words have other senses. A column is one fold. Train the diagnostic on the other seven columns and evaluate all eight held-out nouns. No held-out noun contributes to its own class average or to centering. All nouns are familiar to the underlying language model.

| Class | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Food | apple | banana | orange | pear | egg | bun | sandwich | carrot |
| Music | drum | guitar | piano | trumpet | flute | tambourine | maraca | triangle |
| Vehicles | bicycle | bus | car | train | boat | airplane | truck | tractor |
| Worn | shirt | sock | dress | sweater | shoe | mitten | hat | coat |
| School | pencil | crayon | marker | eraser | ruler | notebook | paintbrush | chalkboard |
| Play | ball | puppet | doll | puzzle | kite | swing | slide | seesaw |
| Tableware | cup | spoon | plate | bowl | jar | fork | mug | bottle |
| Furnishings | bed | pillow | blanket | sheet | chair | table | drawer | sofa |

For each noun, form four sentences. The first two are reference templates and the last two are evaluation templates. Verify identical lengths, one token per noun and identical suffixes after tokenization.

- I found the apple in the picture.
- Look at the apple in the picture.
- Maya saw the apple in the picture.
- We noticed the apple in the picture.

## What to measure

Read all 48 frozen primary language checkpoints, signed and A, B and C, after each training stage for seeds 101, 202 and 303. Use the state of the noun and of the period four tokens later after every layer. Layer zero is the input embedding. The period at layer zero has no access to the noun. As a control, construct untrained networks for the same seeds at depth eight with the standard initialization. These have the initial embedding and first two blocks of the original runs. The remaining random layers are generated all at once.

For each noun average its two reference states. Center by the 56 reference nouns' mean, divide by Euclidean length, average these vectors per class and normalize each class average. Score a held-out noun by cosine similarity to each class average, using the same reference mean and the average of the two evaluation states. Break exact ties by dividing credit equally. Report one score per noun. For sensitivity, repeat the evaluation with the evaluation templates centered on the same 56 reference nouns in those templates. This second score allows unsupervised adjustment to template shifts.

**Primary diagnostic** is mean accuracy at the final period in the final layer at stage four, compared with the same model at initialization and with the four-dimensional log(1 + training token count) baseline. Score the count vector with the same eight folds and cosine rule. Use only counts available through the current lesson at earlier stages. For the scalar total log count use absolute distance to the class mean. At stage four also refit without the music class because its eight nouns were taught the exact same category phrase. Report each class and seed. The category labels are balanced, so chance is 12.5% for eight classes and 14.3% for seven. Do not select a favorable layer after seeing the results.

**Interpretation.** An accurate readout would show that similar nouns leave related signals in these contexts. It cannot establish a dedicated neuron, a concept independent of wording or the use of that signal in text generation. Frequency, repeated phrases, ambiguous meanings and correlations within the curriculum can all help. The 64 nouns are the units of analysis. Repeated prompts, layers and seeds do not create more nouns. No new language training or original validation or test prompts are used.
