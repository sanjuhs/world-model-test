# Nonnegative language model experiments

How does constraining a Transformer’s weights affect what it learns and how selectively we can change its behavior? This repository compares signed, semi-nonnegative, strictly nonnegative and completely positive models on language modeling, entity binding and neuron ablation.

## A result to explore

[Track 11](positive-nn-experiments/TRACK_11_REAL_ENGLISH_REPORT.md) compares six models of about 55 million parameters, each trained on 147,456,000 tokens. When researchers disabled 512 neurons associated with medical text, CleanRail’s loss rose more on medical text and less on the control domains than SwiGLU’s. Before the intervention, SwiGLU predicted general educational text more accurately.

| Validation metric | [CleanRail v2.4c](positive-nn-experiments/positive_lab/runs/track11/eval_val_t11_cleanrail2_sbipolar_boltz_50m_v24c_s101.json) | [SwiGLU](positive-nn-experiments/positive_lab/runs/track11/eval_val_t11_swiglu_50m_s101.json) |
|---|---:|---:|
| Increase in loss on medical text | 0.1187 | 0.0616 |
| Mean increase in loss on three control domains | 0.0071 | 0.0103 |
| Medicine selectivity at 512 neurons | 11.87× | 5.99× |
| General education perplexity before ablation (lower is better) | 66.39 | 57.04 |

Selectivity divides the change in medical loss by the absolute mean change on the controls, with a minimum denominator of 0.01. The [evaluator](positive-nn-experiments/positive_lab/track11_eval.py) uses unrounded losses. The comparison uses one training seed (101) and validation data. Replication with more seeds and held-out testing remain open.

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
python -B -m unittest positive_lab.test_network positive_lab.test_track11_real_cleanrail
```

For the [full test suites](positive-nn-experiments/README.md#running-tests), restore the test inputs and build corpus v3 first. The offline explorers below open directly in a browser after cloning.

## Public artifacts

- [Datasets](https://huggingface.co/datasets/sanjuhs/positive-nn-experiments-corpora) include 112 files for corpus v1 and v2 (1.28 GiB). The [v3 builder](positive-nn-experiments/curriculum/corpus_v3.py) generates the synthetic splits locally.
- [Checkpoints](https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints) include 876 earlier weights (3.71 GiB) and [six Track 11 models](https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints/tree/main/track11/checkpoints_50m) (1.22 GiB). The original Track 11 tokenizer and token shards are absent from these archives. See [reproduction limits and download instructions](positive-nn-experiments/README.md#track-11).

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
