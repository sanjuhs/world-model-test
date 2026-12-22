# Does the destination of attention determine the predicted item?

This is a prospective mechanism check on the [varied-length study](VARIED.md). The earlier [two-item comparison](MECHANISM_AUDIT.md) moved equal attention but changed the total reaching nouns. Here both interventions preserve total noun attention. The design is fixed before scoring these checkpoints.

## Cohort and prompts

Require all 20 final checkpoints from tied B and tied signed, uniform and mixed training, seeds 257, 269, 281, 293 and 307. Check identities, training completion, weight bytes and original source hashes before generating any evaluation prompts. Use the same 450 mixed-length three-person test scenes for the new short frame “item handled by NAME” (`brief`) and the familiar “find the item handled by NAME” (`full`). Ask all three questions in both orders. Keep **all 2,700 prompts per frame and checkpoint**, including every initial failure, very small edit and tie. The same scenes recur across frames, seeds and architectures.

## Intervention

At the true last token in the second layer, find the three distinct object positions by membership in the fixed noun vocabulary. Pick the noun with greatest summed attention across the two heads, breaking exact ties by first occurrence. Name the other two nouns A and B in text order. These letters only denote destinations. Selection uses no label, other prompt, model output or queried owner identity.

1. Keep the unedited prediction over the full vocabulary.
2. In both heads, move all attention on the source noun to A.
3. Start again from the clean weights and move the same attention to B.

Keep every other edge, value and earlier state fixed. Recompute the final attention output, feedforward update and prediction. Check the unedited replay against ordinary inference. Each head’s two edits must have equal moved mass and Euclidean distance, with unchanged total attention on nouns and zero displacement on all other positions. Report the change in the mixed value vector separately. Only scoring uses the answer key.

## Frozen comparisons

The main comparison is **tied B with mixed training on brief**. Report the median and every seed for every setting. Define destination rate as the fraction of the two interventions per prompt whose top word equals the intended destination. The matched baseline is the fraction picking that same destination when the other noun receives the mass. Subtract baseline from destination rate. A constant output gives a zero difference. A positive difference means predictions favor the receiving word. This is a descriptive contrast with no significance threshold.

Also count prompts where both predictions follow their respective destinations, both edits give the same prediction, and all six prompts in a scene follow both destinations. Report clean accuracy, all-six success, edited accuracy, clean destination rate, unchanged top words, newly chosen destinations, and the source noun’s agreement with the clean prediction and answer. Record the destination-versus-rival logit contrast, actual perturbation sizes and all predictions. Report initial successes and failures separately as secondary diagnostics. Never gate the main score on clean correctness.

The intervention relies on known noun positions and uses large, potentially unnatural changes. Equal weight displacement does not equalize changes in the mixed vectors. Content, position, and initial attention on each recipient can differ. This probes final item selection. It leaves open how the source was chosen and whether the model could generalize beyond the templates.

From the project root, run `.venv/bin/python -B -m positive_lab.three_way --run` once training is complete. The command writes only to `positive_lab/runs/three_way/`. Use `.venv/bin/python -B -m unittest positive_lab.test_three_way` for tests with random models and training or synthetic inputs only.
