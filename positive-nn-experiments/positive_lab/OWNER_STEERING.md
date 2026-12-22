# Can a fixed boost redirect attention to a person?

Exploratory intervention fixed before scoring any of these prompts. The earlier intervention silenced the retrieved word immediately before decoding. This test changes the representation of the question **before attention selects an object**. All 20 previously trained [initialization controls](INIT_CONTROL.md) are frozen. Their original retrieval scores and word selectivity are known.

## Counterfactual scenes

Use 500 new pairs of three-person scenes. Every scene contains a noun pair withheld from the original training generator and two other noun pairs from the training partition. Each of the 25 withheld pairs occurs 20 times. The words are familiar. The two versions exchange two names and leave the question and all object positions fixed. The correct answer to the question remains the same. The item handled by a designated different person changes.

For example, ask about Q in both stories and steer toward T. When T and the third person exchange places, the intervention must make the model predict T’s new item. A constant preference for one word or one sentence cannot pass both versions. Q, T and the third person are distinct. A fourth name is absent from both stories.

## The edit and controls

The memory already represents the question by the learned key of the final name, a vector with 48 entries. For each target person, keep the eight entries of its key with the largest absolute magnitude and zero the rest. Normalize this vector to unit length. Add twice this vector to the current query and normalize the sum before using the existing attention and decoder. The same direction for a name applies to every story. It uses no object names, target answers, output weights, story positions or other prompts. The signed models retain the signs of their selected entries. In the projected networks this edit only adds nonnegative values before normalization. No weights are changed.

Compare unedited prediction, a direct replacement of Q by T in the input, and the following controls. Use exact additions in the same coordinates of the original query space. Normalization can change the lengths of the actual displacements, so record those too.

- Rotate the eight-entry direction by 24 coordinates, preserving its norm, number of nonzero entries and signs.
- Use the top eight entries for the absent name. Report how often the original answer survives.
- Compare four and all 48 target entries with eight at the same dose of two.
- Compare doses of 0.5 and 1 with 2 at eight entries.

## Decision and interpretation

The primary comparison is the eight-entry, dose-two edit versus rotation in the five dense projected networks. Require both unedited answers correct and both edited answers to follow T for a pair to pass. All 500 pairs stay in the denominator. Call this reliable redirection only if at least four of five runs pass at least 90% of pairs and exceed their rotated control by 50 percentage points or more. Report every seed, along with dense free and both sparse starts as secondary comparisons. Compare the untouched output and the direct name substitution against the original implementation. Store predictions over the full 62-word vocabulary.

A positive result would show that a short list of coordinates from a known name can redirect a dedicated name lookup. The steering vector is derived from that name’s own embedding, and the question has an explicit name slot. This does not identify an emergent concept of ownership, a semantic neuron, or an effect in the language models. Since the edit supplies the target person, choosing the other person is an intentional error relative to the unedited question.
