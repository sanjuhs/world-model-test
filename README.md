# Nonnegative language model experiments

How does constraining a Transformer’s weights affect what it learns and how selectively we can change its behavior? This repository compares signed, semi-nonnegative, strictly nonnegative and completely positive models on language modeling, entity binding and neuron ablation.

## What the experiments show

On the same **65,536 general-education predictions**, Semi-SwiGLU and dense SwiGLU both scored **56.71 perplexity**. The archived activation measurements show that Semi concentrated its activity in fewer units. This makes it a useful candidate for studying whether a nonnegative weight constraint can preserve language quality while making features easier to isolate.

| Model | Matched perplexity ↓ | Change vs dense, 95% window interval | Archived effective width |
|---|---:|---:|---:|
| Dense SwiGLU | 56.71 | reference | 412.46 |
| Semi-SwiGLU | 56.71 | +0.01% (−0.84% to +0.87%) | 36.52 |
| Signed TopK | 56.33 | −0.66% (−1.46% to +0.14%) | 48.20 |
| CleanRail v2.4c | 68.27 | +20.39% (+19.26% to +21.47%) | 26.67 |

These are validation results for one training seed at about 55 million parameters. The intervals cover variation across sampled windows. The top three models are too close to rank confidently. In a separate check, removing topic-associated neurons disrupted prediction more than random removal in all eight comparisons. The ranking changed with the sample, and a loss increase alone cannot show that the model forgot a skill.

- [Reproduce the six-model comparison](positive-nn-experiments/track11_review/README.md) or inspect [per-window losses](positive-nn-experiments/track11_review/paired_results.json) and [neuron interventions](positive-nn-experiments/track11_review/gating_results.json).
- [Review the earlier experiments and corrections](positive-nn-experiments/EARLIER_REVIEW.md), including sample counts, split overlap, and the distinction between prediction loss and correct answers.
- [Plan a controlled replication](positive-nn-experiments/track11_review/README.md#before-scaling) with a signed control that starts with the same weights as Semi.

## Quick start

Use Python 3.12 on macOS or Linux. This check trains and evaluates small models on temporary data. It needs no external checkpoints or GPU.

```bash
git clone https://github.com/sanjuhs/world-model-test.git
cd world-model-test/positive-nn-experiments
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r positive_lab/requirements.txt
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0
python -B track11_review/verify.py
python -B -m unittest positive_lab.test_network positive_lab.test_track11_real_cleanrail \
  positive_lab.test_track11_control positive_lab.test_track11_protocol
```

For the [full test suites](positive-nn-experiments/README.md#running-tests), restore the test inputs and build corpus v3 first. The offline explorers below open directly in a browser after cloning.

## Public artifacts

- [Datasets](https://huggingface.co/datasets/sanjuhs/positive-nn-experiments-corpora) include 112 files for corpus v1 and v2 (1.28 GiB). The [v3 builder](positive-nn-experiments/curriculum/corpus_v3.py) generates the synthetic splits locally.
- [Checkpoints](https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints) include 876 earlier weights (3.71 GiB) and [six Track 11 models](https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints/tree/main/track11/checkpoints_50m) (1.22 GiB). The [replay tools](positive-nn-experiments/track11_review/README.md#reproduce-the-checks) include a reconstructed tokenizer and regenerate the seven verified review inputs. The original full Track 11 shards and tokenizer digest remain unavailable.

## License and citation

Original code is available under the [Apache License 2.0](LICENSE). The [provenance guide](LICENSING.md) covers separate terms for data, weights and other materials. Please use [CITATION.cff](CITATION.cff) and identify the code revision, data manifest, model and seeds in published comparisons.

## Experiment Index

| Phase / Artifact | Summary & Report |
|---|---|
| **Track 11** | [Real English and CleanRail v2](positive-nn-experiments/TRACK_11_REAL_ENGLISH_REPORT.md) · [Raw results](positive-nn-experiments/positive_lab/runs/track11/) |
| **Tracks 7–10** | [GPU and CleanRail](positive-nn-experiments/TRACKS_7_9_GPU_REPORT.md) · [Hybrid models and Triton](positive-nn-experiments/TRACK_10_HYBRID_TRITON_REPORT.md) |
| **Synthetic curricula** | [Corpus design](positive-nn-experiments/CURRICULUM.md) · [Corpus v3 data card and split audit](positive-nn-experiments/corpus_v3/DATASET_CARD.md) |
| **Overview & Overnight Suite** | [positive-nn-experiments/README.md](positive-nn-experiments/README.md) · [MORNING_REPORT.md](positive-nn-experiments/MORNING_REPORT.md) · [EXPERIMENT_NOTES.md](positive-nn-experiments/EXPERIMENT_NOTES.md) |
| **Interactive Offline Explorers** | [LAYER_EXPLORER.html](positive-nn-experiments/LAYER_EXPLORER.html) · [NAME_EXPLORER.html](positive-nn-experiments/NAME_EXPLORER.html) · [WORD_EXPLORER.html](positive-nn-experiments/WORD_EXPLORER.html) |
| **Phase 0 (Architecture Repairs)** | [positive_lab/runs/phase0/README.md](positive-nn-experiments/positive_lab/runs/phase0/README.md) · [GEMINI_REVIEW.md](positive-nn-experiments/positive_lab/runs/phase0/GEMINI_REVIEW.md) |
| **Phase 0.5 (3-Seed Semi, Strict Readout 2×2, Binding Ablation)** | [positive_lab/runs/phase05/README.md](positive-nn-experiments/positive_lab/runs/phase05/README.md) · [GEMINI_REVIEW.md](positive-nn-experiments/positive_lab/runs/phase05/GEMINI_REVIEW.md) |
| **Phase 1 (10M v2 Wave 1: Semi vs. Signed ReLU vs. GELU + L2–7 Features)** | [positive_lab/runs/phase1/README.md](positive-nn-experiments/positive_lab/runs/phase1/README.md) · [GEMINI_REVIEW.md](positive-nn-experiments/positive_lab/runs/phase1/GEMINI_REVIEW.md) |
| **Phase 1.5 (Comprehension Diagnostics, Track C Binding & Balanced Check)** | [positive_lab/runs/phase15/README.md](positive-nn-experiments/positive_lab/runs/phase15/README.md) · [GEMINI_REVIEW.md](positive-nn-experiments/positive_lab/runs/phase15/GEMINI_REVIEW.md) |
| **Legacy Thread 1 & Colab Runs** | [PHASE_2.md](positive-nn-experiments/PHASE_2.md) · [RUN_STATUS.md](positive-nn-experiments/RUN_STATUS.md) · [results_colab_full/summary_report.md](positive-nn-experiments/results_colab_full/summary_report.md) |
| **Background Notes** | [BRAINSTORM.md](BRAINSTORM.md) · [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) · [world_model_guide.html](world_model_guide.html) |
