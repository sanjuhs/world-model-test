# Nonnegative & Semi-Nonnegative Language Model Experiments

Research workspace investigating strictly nonnegative, completely positive (CP), and semi-nonnegative causal Transformer language models — focusing on language modeling quality, sparse interpretable representations, and entity-value binding.

## Public Model Checkpoints (Hugging Face)

All **876 PyTorch model checkpoints (`3.71 GiB`)** across the entire experimental suite (overnight runs, Colab L4 smoke/full runs, Phase 2 legacy scaling, Phase 0, Phase 0.5, Phase 1, Phase 1.5, and the balanced speaker diagnostic) are hosted publicly on Hugging Face:

- **Hugging Face Model Repository:** https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints
- **SHA-256 Manifest:** https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints/blob/main/checkpoints_manifest.json

Every `.pt` checkpoint is stored at its exact relative path under `positive-nn-experiments/`, so downloading the repository directly into `positive-nn-experiments/` restores every checkpoint in place for exact replay, scoring, or cloud continuation.

## Cloud Environment Replication

```bash
# 1. Clone code, reports, dashboards, and corpus provenance manifests
git clone https://github.com/sanjuhs/world-model-test.git
cd world-model-test/positive-nn-experiments

# 2. Set up Python environment (verified with Python 3.11+, PyTorch 2.8.0)
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.8.0 tokenizers==0.22.2 numpy==2.2.6 huggingface_hub

# 3. Restore all 876 model checkpoints (3.71 GiB) directly into place
hf download sanjuhs/positive-nn-experiments-checkpoints \
  --repo-type model \
  --local-dir .
```

To restore only a specific phase on a smaller cloud instance:

```bash
# Example: Phase 1 and Phase 1.5 checkpoints only
hf download sanjuhs/positive-nn-experiments-checkpoints \
  --repo-type model \
  --include "positive_lab/runs/phase1/**" \
  --include "positive_lab/runs/phase15/**" \
  --local-dir .
```

If you also need the packed local training/validation corpora (`corpus_v1/` and `corpus_v2/`, excluded from GitHub because they are ~1.3 GB and regenerable with verified SHA-256 manifests in `corpus_v1/data/manifest.json` and `corpus_v2/data/manifest.json`), rebuild them from `positive-nn-experiments/`:

```bash
# Verify automated test suites
.venv/bin/python -B -m unittest discover -s positive_lab -p 'test_*.py'
.venv/bin/python -B -m unittest discover -s curriculum -p 'test_*.py'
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
