# Local experiment guide

Start with [the current report](../MORNING_REPORT.md), [actual corpus examples](../corpus_v1/PREVIEW.md), [the design memo](../CURRICULUM.md) and [the audit of shortcuts](corpus_review.md). All commands here run from the directory containing this project's .venv, one level above this file. No GPU service or model API is required for the lab. The separate Gemini study uses its own scripts and environment.

## Read a result

- [Inspect all eight layers](../LAYER_EXPLORER.html) of model B. The local viewer includes the full weights from three seeds before and after the grammar lesson. The [checks](explorer/layer_parity.json) compare all archived verb choices and 14 traces, including eight edits.
- [Redirect a name](../NAME_EXPLORER.html) before lookup or [silence word activations](../WORD_EXPLORER.html) after lookup. Both demos let you compare matched nonnegative and signed models. The [build guide](explorer/README.md) records the offline checks and a limitation in the original steering source manifest.
- [The fixed task](PROTOCOL.md) teaches a single answer in a 50-word vocabulary. [The fully nonnegative follow-up](runs/tied_primary/README.md) records the signs of floating-point operations. [Controlled changes to attention](runs/tied_mechanism/README.md) compare changing an item's weight with the same amount diverted to an earlier token.
- [Scale and wording](RETRIEVAL.md) covers the failed one-layer runs, depth and width, two types of clauses and fresh training seeds. [Multiple owners](TRANSFER.md) adds a harder test. Retrieval models start from random weights and share no checkpoints with the language models.
- [The mechanism audit](MECHANISM_AUDIT.md) explains a shortcut that solves the original task. [Variable-length facts](VARIED.md) test that shortcut on new noun combinations with 450 scenes per condition. [Matched training streams](VARIED_DATA.md) each contain 99,900 prompts. [Three-item interventions](THREE_WAY.md) compare moving attention to different nouns while keeping the total on nouns fixed.
- [Separate address and content vectors](SCOPE.md) test a different, specialized associative memory on fresh assignments. [Data and limits](SCOPE_DATA.md) explain the role of punctuation and word spacing.
- [Multiple objects per person](ACTION.md) tests the frozen memory. [Learning to use actions](COMPOSE.md) retrains a new model with controlled questions. [Content features](WORD_UNITS.md) examines the original memory’s output and [initialization controls](INIT_CONTROL.md) test how the starting weights affect the comparison.
- [Owner steering](OWNER_STEERING.md) adds a direction from a familiar name to the question vector before attention. The [paired results](runs/owner_steering/README.md) test whether the output follows a different person when their item changes across stories.
- [The language study](progression.py) trains on every original target from the four-stage corpus. The latest completed stage of each model has both a JSON record and a PyTorch checkpoint. A progress file contains a small validation slice. Use the full validation field in the JSON file for comparisons.
- [The control plan](CONTROLS.md) separates growing the network, adding early predictions and changing lesson order. [The tied language follow-up](tied_lm.py) adds two exploratory models. The first uses the competition rule and nonnegative factors. The second uses signed factors.
- [The control audit](runs/control_audit/README.md) verifies the saved exam and the 45 checkpoints. Compare results for the last lesson with the pooled test. The command without `--write` checks the existing audit.
- [Nonnegative threshold replacement](HILL.md) tests whether a smooth gate improves next-token learning. The nine follow-up runs share the same seeds, token budget and growth schedule as the original A and C comparisons. Scores use validation data only.
- [Residual update experiment](RESIDUAL.md) reuses the three linear_C runs from the threshold experiment. Nine additional runs isolate attention strength and divisive suppression. They use the same budget and only validation for [scoring](runs/residual_eval/README.md).
- [The category probe](NOUN_PROBE.md) reads the hidden states of all 48 primary language checkpoints and twelve untrained controls. [Results by layer and seed](runs/noun_probe/README.md) compare these states with a baseline using training frequencies alone.
- [Subject–verb agreement](AGREEMENT.md) compares 18 frozen eight-layer models and 18 untrained references on [1,280 new prompts](AGREEMENT_DATA.md). The [layer swaps](runs/agreement/README.md) exchange just the subject state and measure how much that affects the next word. Run the evaluator with `--verify` instead of `--run` to check the saved archive. Scoring without `--write` checks the computed report.
- [A separate grammar lesson](NUMBER_LESSONS.md) then uses those prompts as teaching examples for 36 copies of the models. The [new challenge](NUMBER_TRANSFER_DATA.md) withholds subject and location nouns from the lesson. [Results](runs/lesson_eval/README.md) include transfer to new words, the change in prose loss and external measurements of grammatical number by layer. These 160-step continuations are excluded from the 63 full-corpus runs. To verify without additional training or evaluation, use `.venv/bin/python -B -m positive_lab.lesson_report`.
- [Calibration](CALIBRATION.md) uses two halves of validation to estimate and score one temperature per model. The [mixture experiment](MIXTURE.md) tests whether combining the two predictors helps on the same scoring half.
- [The loss-weighting follow-up](ANSWER_LOSS.md) starts from final language checkpoints and uses two independent 1,024-step continuations on the same existing training questions. [The evidence controls](evidence_check.py) check whether removing or swapping the passage changes answers on validation. These runs have separate files and never enter the primary language or reserved social exam.
- Development diagnostics measure forced choice, free answers, four-way groups and short continuations. Their prompts were visible during development. The separate [social challenge](../corpus_v1/social_challenge/README.md) has a reserved subset. Its score and [the final corpus score](final_exam.py) are gated on all 12 primary language runs. Controls enter the final corpus comparison only as complete groups.
- [Gemini results](../gemini_stability/) are independent. The original [Colab checkpoints](../results_colab_full/) use another implementation and vocabulary.

## Check an active job

Training began overnight on 22 December 2026 in India. All long-running CPU jobs have a training deadline of 09:10 IST. Stage boundaries are restart points. Independent evaluation processes pick up completed checkpoints, each with a separate lock, and stop with the full cohort or the 09:20 cutoff. The morning check is scheduled separately in Codex. No job should be launched twice. The local machine must stay awake and powered.

```sh
date
ps -Ao pid,etime,pcpu,command | grep -E 'positive_lab[.](progression|controls|tied_lm|transfer|varied_run|scope|hill_lm|residual_lm|mixture|refresh|answer_loss|evidence_report)|positive_lab/overnight[.]sh'
tail -n 5 positive_lab/runs/{overnight,controls,tied64,transfer,varied,scope,hill,residual,refresh,evaluation,answer_loss,evidence_check}.log
```

Raw checkpoints, corpus records and caches are local experiment files. An abbreviated stage name such as C_101_s2 means model C, initialization 101, and the end of the second lesson. The primary queue finished three seeds and four architectures, 48 saved training stages. The controls contributed 108 stages and the tied models another 24. Those 45 models received test scores. Nine gate experiments and nine residual experiments added 72 stages with validation scores only. Each of the 63 runs used the same 10,001,748 targets, totaling 630,110,124 with repetition.

## Refresh or verify

For the archived models, follow the [offline demo build and test instructions](explorer/README.md) before regenerating the reports. The name demo pins the saved steering summary so a new experiment with different weights or metadata cannot silently change the demo. The three demos can be omitted in a separate working copy for new training runs.

The first command scores available saved models without starting training. If another evaluator holds the lock, it exits immediately. The second command only rewrites summaries from saved results. Test both suites on the same machine using the pinned [dependencies](requirements.txt).

```sh
.venv/bin/python -m positive_lab.refresh
.venv/bin/python -m positive_lab.report
.venv/bin/python -m unittest discover -s curriculum -t . -q
.venv/bin/python -m unittest discover -s positive_lab -t . -q
```

## Reproduce

Build the corpus as described in [the memo](../CURRICULUM.md). Run the following in a fresh working copy to reproduce the experiments. The primary trainer writes to its named directory. Keep prior results when changing settings, give new studies their own tags and compare all seeds. The commands with a deadline below use a relative six-hour maximum per invocation for offline reproduction. The local training cutoff was 09:10 IST (1797910800). The initialization control used an earlier cutoff of 05:55 IST. The same training commands resume missing stages if interrupted, recomputing any partial stage.

```sh
.venv/bin/python -m curriculum.binding
.venv/bin/python -m curriculum.flex
.venv/bin/python -m curriculum.social_challenge
.venv/bin/python -m positive_lab.run --kinds signed A B C --seeds 17 29 41 53 67 --steps 600 --test --tag primary48
.venv/bin/python -m positive_lab.stress
.venv/bin/python -m positive_lab.mechanism
.venv/bin/python -m positive_lab.distance
.venv/bin/python -m positive_lab.spacing --far
.venv/bin/python -m positive_lab.flex_run
bash positive_lab/scale.sh
.venv/bin/python -m positive_lab.tying
.venv/bin/python -m positive_lab.tied_primary
.venv/bin/python -m positive_lab.tied_mechanism
.venv/bin/python -m positive_lab.b_curriculum
.venv/bin/python -m positive_lab.transfer
.venv/bin/python -m positive_lab.offset_probe
.venv/bin/python -m positive_lab.varied_run --deadline "$(( $(date +%s) + 21600 ))"
.venv/bin/python -B -m positive_lab.three_way --run
.venv/bin/python -B -m positive_lab.scope --deadline "$(( $(date +%s) + 21600 ))"
.venv/bin/python -B -m positive_lab.action
.venv/bin/python -B -m positive_lab.word_units --run
.venv/bin/python -B -m positive_lab.init_control --run --deadline "$(( $(date +%s) + 21600 ))"
.venv/bin/python -B -m positive_lab.owner_steering --run
.venv/bin/python -B -m positive_lab.compose --deadline "$(( $(date +%s) + 21600 ))"
bash positive_lab/overnight.sh "$(( $(date +%s) + 21600 ))"
.venv/bin/python -m positive_lab.controls --deadline "$(( $(date +%s) + 21600 ))"
.venv/bin/python -m positive_lab.tied_lm --deadline "$(( $(date +%s) + 21600 ))"
.venv/bin/python -m positive_lab.answer_loss --deadline "$(( $(date +%s) + 21600 ))"
.venv/bin/python -m positive_lab.evidence_report
.venv/bin/python -B -m positive_lab.hill_lm --deadline "$(( $(date +%s) + 21600 ))"
.venv/bin/python -B -m positive_lab.hill_eval --run
.venv/bin/python -B -m positive_lab.residual_lm --deadline "$(( $(date +%s) + 21600 ))"
.venv/bin/python -B -m positive_lab.residual_eval --run
.venv/bin/python -B -m positive_lab.calibration --run
.venv/bin/python -B -m positive_lab.mixture --run
.venv/bin/python -B -m positive_lab.mixture --verify
.venv/bin/python -m positive_lab.refresh
.venv/bin/python -B -m positive_lab.control_audit --write
.venv/bin/python -B -m positive_lab.noun_probe --run
.venv/bin/python -B -m positive_lab.agreement_eval --run
.venv/bin/python -B -m positive_lab.agreement_report --write
.venv/bin/python -B -m positive_lab.number_lessons --run --deadline "$(( $(date +%s) + 21600 ))"
.venv/bin/python -B -m positive_lab.lesson_eval --run --deadline "$(( $(date +%s) + 21600 ))"
.venv/bin/python -B -m positive_lab.lesson_report --write
.venv/bin/python -B -m positive_lab.report
```

Reports can contain generated text that is wrong or unfinished. Count task success using the recorded labels and the full registered denominator. Avoid choosing a lucky seed, borrowing a test answer during training or extrapolating these experiments to large models.
