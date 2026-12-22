# Nonnegative & Semi-Nonnegative Language Model Experiments

Research workspace investigating strictly nonnegative, completely positive (CP), and semi-nonnegative causal Transformer language models — focusing on language modeling quality, sparse interpretable representations, and entity-value binding.

## Public Hugging Face Artifacts (Weights & Datasets)

All model weights and training/evaluation corpora for this experiment are hosted publicly side by side on Hugging Face, preserving exact relative paths under `positive-nn-experiments/` with full SHA-256 manifests:

| Artifact | Public Hugging Face Repo | Contents | SHA-256 Manifest |
|---|---|---|---|
| **Model Checkpoints** | https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints | **876** `.pt` checkpoints (`3.71 GiB`) across overnight, Colab L4, Phase 2 legacy, Phase 0, 0.5, 1, 1.5, and balanced diagnostic | [`checkpoints_manifest.json`](https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints/blob/main/checkpoints_manifest.json) |
| **Datasets & Curricula** | https://huggingface.co/datasets/sanjuhs/positive-nn-experiments-corpora | **112** files (`1.28 GiB`) covering full `corpus_v1` (10M + binding/flex/social challenge/source) and `corpus_v2` (40M + sources + verification cache) | [`datasets_manifest.json`](https://huggingface.co/datasets/sanjuhs/positive-nn-experiments-corpora/blob/main/datasets_manifest.json) |

## Cloud Environment Replication

Run the following commands on any fresh cloud machine to restore the complete workspace (code + datasets + all 876 checkpoints) in place:

```bash
# 1. Clone code, reports, dashboards, and provenance manifests
git clone https://github.com/sanjuhs/world-model-test.git
cd world-model-test/positive-nn-experiments

# 2. Set up Python environment (verified with Python 3.11+, PyTorch 2.8.0)
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.8.0 tokenizers==0.22.2 numpy==2.2.6 huggingface_hub

# 3. Restore all datasets (corpus_v1 + corpus_v2, 1.28 GiB) directly into place
hf download sanjuhs/positive-nn-experiments-corpora \
  --repo-type dataset \
  --local-dir .

# 4. Restore all 876 model checkpoints (3.71 GiB) directly into place
hf download sanjuhs/positive-nn-experiments-checkpoints \
  --repo-type model \
  --local-dir .
```

To restore a lighter subset on a smaller cloud disk:

```bash
# Skip the 472 MiB TinyStories range-verification cache in corpus_v2
hf download sanjuhs/positive-nn-experiments-corpora \
  --repo-type dataset \
  --exclude "corpus_v2/cache/**" \
  --local-dir .

# Fetch Phase 1 and Phase 1.5 checkpoints only
hf download sanjuhs/positive-nn-experiments-checkpoints \
  --repo-type model \
  --include "positive_lab/runs/phase1/**" \
  --include "positive_lab/runs/phase15/**" \
  --local-dir .
```

```bash
# Verify automated test suites
.venv/bin/python -B -m unittest discover -s positive_lab -t . -p 'test_*.py'
.venv/bin/python -B -m unittest discover -s curriculum -t . -p 'test_*.py'
```

## Experiment Index

| Phase / Artifact | Summary & Report |
|---|---|
| **Overview & Overnight Suite** | [positive-nn-experiments/README.md](positive-nn-experiments/README.md) · [MORNING_REPORT.md](positive-nn-experiments/MORNING_REPORT.md) · [EXPERIMENT_NOTES.md](positive-nn-experiments/EXPERIMENT_NOTES.md) |
| **Interactive Offline Explorers** | [LAYER_EXPLORER.html](positive-nn-experiments/LAYER_EXPLORER.html) · [NAME_EXPLORER.html](positive-nn-experiments/NAME_EXPLORER.html) · [WORD_EXPLORER.html](positive-nn-experiments/WORD_EXPLORER.html) |
| **Phase 0 (Architecture Repairs)** | [positive_lab/runs/phase0/README.md](positive-nn-experiments/positive_lab/runs/phase0/README.md) · [GEMINI_REVIEW.md](positive-nn-experiments/positive_lab/runs/phase0/GEMINI_REVIEW.md) |
| **Phase 0.5 (3-Seed Semi, Strict Readout 2×2, Binding Ablation)** | [positive_lab/runs/phase05/README.md](positive-nn-experiments/positive_lab/runs/phase05/README.md) · [GEMINI_REVIEW.md](positive-nn-experiments/positive_lab/runs/phase05/GEMINI_REVIEW.md) |
| **Phase 1 (10M v2 Wave 1: Semi vs. Signed ReLU vs. GELU + L2–7 Features)** | [positive_lab/runs/phase1/README.md](positive-nn-experiments/positive_lab/runs/phase1/README.md) · [GEMINI_REVIEW.md](positive-nn-experiments/positive_lab/runs/phase1/GEMINI_REVIEW.md) |
| **Phase 1.5 (Comprehension Diagnostics, Track C Binding & Balanced Check)** | [positive_lab/runs/phase15/README.md](positive-nn-experiments/positive_lab/runs/phase15/README.md) · [GEMINI_REVIEW.md](positive-nn-experiments/positive_lab/runs/phase15/GEMINI_REVIEW.md) |
| **Legacy Thread 1 & Colab Runs** | [PHASE_2.md](positive-nn-experiments/PHASE_2.md) · [RUN_STATUS.md](positive-nn-experiments/RUN_STATUS.md) · [results_colab_full/summary_report.md](positive-nn-experiments/results_colab_full/summary_report.md) |
| **Background Notes** | [BRAINSTORM.md](BRAINSTORM.md) · [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) · [world_model_guide.html](world_model_guide.html) |
