# Can an all-nonnegative language model use a story’s earlier facts?

[Local training progress and samples](positive_lab/runs/phase2/README.md) · [Corpus and paired reading examples](corpus_v2/README.md) · [The previous study](MORNING_REPORT.md)

## What changed after the first ten million tokens

Shuffling improved Tied B on all three seeds. It is now the leading fully nonnegative language candidate in this study. The small difference in story scores between shuffled Tied B and C is inconclusive. C had lower story perplexity in seeds 101 and 202, Tied B in 303.

| Model and order | Overall perplexity | Story perplexity | Earlier context gain |
|---|---:|---:|---:|
| Tied B, staged | 85.47 | 43.24 | +0.02084 |
| Tied B, shuffled | 62.17 | 36.72 | +0.00982 |
| C, staged | 76.22 | 42.98 | +0.00394 |
| C, shuffled | 69.71 | 37.06 | +0.00333 |
| Signed, shuffled | 41.41 | 16.03 | +0.17888 |
| Previous-token predictor | 62.07 | 40.82 | 0 by construction |

The perplexities use the [original v1 test](positive_lab/runs/phase2/mixed_exam/README.md), including its 102,750 prose tokens. Results are exploratory because this split was used to plan the follow-up. The [earlier-context gain](positive_lab/runs/context_v2/README.md) measures the effect of breaking the match between an earlier prefix and the target, with the last eight inputs fixed. The unit is nats per matched validation token. Higher is better. Among 45,429 matches, only 125 prose targets actually differ in earlier input. Most of the evidence comes from exercises. A smaller loss does not establish better recall.

**Why mix the lessons?** During the last phase C improved on lesson four, but its third-lesson loss rose by 0.078 nats on average. Under shuffling it improved by 0.085 on that same third lesson. Both directions repeated across all three seeds. C finished with a better fourth-lesson score under staging. Maintaining earlier skills while continuing to learn harder ones is a plausible explanation. [Same-text comparison at six and eight layers](positive_lab/runs/phase2/order/README.md)

**How readable is it?** The signed model scores 16.03 on test prose yet one seed continued the Betty story with a tree, then an unrelated bird repeating the same offer. Tied B produced readable openings followed by loops or unrelated exercises. Compare the actual outputs at the top link. No universal perplexity threshold marks fluent generation.

## What would change the recommendation?

1. **Quality.** Compare the 20M, 30M, 40M and 50M milestones on both the original and new validation stories. Compare each constrained model with the original signed 10M result and the signed model at equal training targets. Check consistency across all seeds and inspect unfiltered generations for loops, switches into question mode and consistency with the prompt. The new held-out test is kept separate from model selection.
2. **Memory.** [Who kept what?](positive_lab/runs/phase2/distance/README.md) asks about both people before and after swapping two objects. At 10M none of the shuffled models reliably handled both questions in both versions. [Answer transfer](positive_lab/runs/phase2/qa/README.md) compares 306 related validation families with a question-only baseline. Prioritize correct changes across the whole family over an isolated exact answer.
3. **Context length.** The [128 and 256 study](positive_lab/runs/phase2/windows/results.md) matches training updates and tests 403 late tokens in 77 stories. At seed 101 Tied B gained 0.215 nats under 256 training and inference. At equal length it gained only 0.006 nats against unrelated older words, with a story bootstrap interval spanning zero. Expanding to 2,048 or 4,096 would require material with relevant dependencies at those distances. The longest new documents are capped at 512. One full 2,048-token attention matrix has 256 times as many entries as a full 128-token one. That ratio applies only to the matrix.
4. **Causal control.** [Activation replacement](positive_lab/runs/phase2/patch/README.md) changes the object state at a single position. At 10M the change barely depended on which person the question named. Compare effects for the relevant and irrelevant questions. A large change on both is weak evidence for a specialized representation.

## Current runs

| Experiment | Design | Results |
|---|---|---|
| Shuffled Tied B | Three seeds from scratch. Same shuffled v1 batches and growth as C. | [Frozen comparison](positive_lab/runs/phase2/mixed_exam/README.md) |
| Extra training on familiar text | Seed 101 for C, Tied B and signed. One more pass on v1. | [Replay](positive_lab/runs/phase2/replay/) |
| New curriculum | Three seeds per model, starting at the shuffled 10M checkpoints. Four mixed waves, up to 50,002,114 total targets each. | [Fresh](positive_lab/runs/phase2/fresh/) |
| More width | Seed 101, 64 versus 128 features at the same depth, 788,481 versus 2,099,201 parameters. | [Pilot](positive_lab/runs/phase2/width128/) |
| Standard Transformer | Separate 800,384-parameter reference with conventional causal attention, LayerNorm and GELU. Seed 101. | [Training](positive_lab/runs/phase2/standard/train.log) |
| Longer input | Matched 250,195-target adaptations of the original models, 128 versus 256. Independent of the 50M runs. | [Design](positive_lab/runs/phase2/windows/README.md) |

Tied B uses positive factors and divisive competition. C subtracts a threshold and has a signed intermediate. Signed in the table uses the lab's custom attention. The standard Transformer has its own measurements. The main 50M design holds the window at 128 and depth at eight after the original growth schedule. Continuations preserve the AdamW state, refresh the learning-rate schedule each wave at a peak of 0.0015, and retain the 80/20 final and intermediate loss mix. The replay and fresh waves differ in content, lengths and number of updates. The comparison cannot isolate novelty alone.

## Local operation

Each local study has its own directory and stops after its assigned budget. Exact shell commands and start times are recorded in [job files](positive_lab/runs/phase2/). Check the timestamp of the live report. The monitor scans completed checkpoints until all 48 tracked entries are evaluated or no new entry is found for two hours. It scores completed models on validation only. Training processes run independently of that monitor. Keep the Mac powered and awake. The launchers use temporary idle-sleep prevention. A forced sleep, reboot or loss of power interrupts progress. Rerunning a training command skips complete stages and restarts an interrupted stage.

The commands below are for verification or resuming monitoring from the project directory after an interruption. The first checks all hashes, target encodings, family boundaries and loader windows. The last two reevaluate only completed checkpoints and use cached results when available.

```sh
.venv/bin/python -B -m curriculum.v2_pack --verify --full
.venv/bin/python -B -m positive_lab.context_v2 --verify
.venv/bin/python -B -m positive_lab.phase2_patch
.venv/bin/python -B -m positive_lab.phase2_watch --follow
```

[Training code](positive_lab/phase2_train.py) · [Shuffling](positive_lab/mixed_tied.py) · [Standard Transformer](positive_lab/standard_v2.py) · [Wider model](positive_lab/width_v2.py) · [Context pilot](positive_lab/window_v2.py) · [Gemini investigation](gemini_context_v2/)
