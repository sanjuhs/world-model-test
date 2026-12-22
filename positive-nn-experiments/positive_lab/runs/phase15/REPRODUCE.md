# Reproducing Phase 1.5

Use the original positive-nn-experiments environment, local corpora, and verified Phase 1 control. The review archive includes sources for this phase, metrics and the offline viewer. It omits raw training files, checkpoints, optimizer states and local process records. Keep the original [decision rules](../../PHASE15.md) and source files unchanged if reusing checkpoints.

## Language

Run from positive-nn-experiments. The seed-101 scripts verify existing completed files before reuse.

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -Bu -m positive_lab.phase15_audit
.venv/bin/python -Bu -m positive_lab.phase15_train answer
.venv/bin/python -Bu -m positive_lab.phase15_train contrast
for arm in baseline answer contrast; do
    .venv/bin/python -Bu -m positive_lab.phase15_score "$arm"
done
.venv/bin/python -Bu -m positive_lab.phase15_score_report
.venv/bin/python -Bu -m positive_lab.phase15_transfer
.venv/bin/python -Bu -m positive_lab.phase15_view
```

Training uses the original input and target byte hashes, including masks and padding. After the training labels are aligned to the original windows, the two losses differ in how they use answer positions. QA starts at the first target after the full prompt. Its first input is the last prompt token. Wrong completions contribute only to the differentiable training-family ranking term. All true and alternative suffixes end in EOS. Validation uses the original unweighted estimator.

## Independent controls

Follow the [signed retrieval report](binding/README.md) and the [full-sharing follow-up](lookup/README.md) to rerun those comparisons. All use separate weights and the small retrieval vocabulary.

The clipping audit uses local snapshots. For a fresh run, start `positive_lab.phase15_snapshots` in a separate process before the first 1,000 updates of each language arm so it can retain the temporary optimizer states at 1,000 through 6,000. Replaying these states does not write model weights.

```sh
for arm in answer contrast report; do
    .venv/bin/python -Bu -m positive_lab.phase15_clip "$arm"
done
for arm in baseline answer contrast report; do
    .venv/bin/python -Bu -m positive_lab.phase15_fit_check "$arm"
done
.venv/bin/python -Bu -m positive_lab.phase15_names
.venv/bin/python -Bu -m positive_lab.phase15_speaker
.venv/bin/python -Bu -m positive_lab.phase15_name_outputs
.venv/bin/python -B -m unittest discover -s positive_lab -t .
.venv/bin/python -B -m unittest discover -s curriculum -t .
```

The original [Phase 1 report](../phase1/README.md) contains the matched control and earlier reference cohorts. The full training-set replay, name substitutions and second-speaker questions are exploratory. They cannot change the gate. The family viewer uses synthetic v2 validation questions and decoded predictions only.

## Synthetic follow-up

Use the [separate synthetic protocol](balanced/PROTOCOL.md) and [copy comparison](balanced/COPY_PROTOCOL.md). Run the following commands in order. They do not load any of the v2 model weights.

```sh
export RAYON_NUM_THREADS=1
.venv/bin/python -Bu -m positive_lab.phase15_balanced 2
.venv/bin/python -Bu -m positive_lab.phase15_balanced 8
.venv/bin/python -Bu -m positive_lab.phase15_pointer
.venv/bin/python -Bu -m positive_lab.phase15_wording
.venv/bin/python -B -m unittest positive_lab.test_phase15_pointer_audit
.venv/bin/python -B -m positive_lab.test_phase15_pointer_audit
```

The name-output analysis is a separate frozen-checkpoint check on v2. All synthetic runs use the existing tokenizer. The two depth checkpoints and copy weights are separate from the main experiment.
