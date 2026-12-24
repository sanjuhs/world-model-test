# Positive NN Experiments

Experimental codebase, curricula, unit tests, interactive offline explorers, and verified validation reports for strictly nonnegative, completely positive (CP), and semi-nonnegative language models.

## Public Hugging Face Artifacts (Weights & Datasets)

Both the full model checkpoints and the full `corpus_v1` / `corpus_v2` datasets are publicly hosted side by side on Hugging Face with SHA-256 verification:

| Artifact | Public Hugging Face Repo | Contents | Manifest |
|---|---|---|---|
| **Model Checkpoints** | https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints | **876** `.pt` files (`3.71 GiB`) | [`checkpoints_manifest.json`](https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints/blob/main/checkpoints_manifest.json) |
| **Datasets & Curricula** | https://huggingface.co/datasets/sanjuhs/positive-nn-experiments-corpora | **112** files (`1.28 GiB`) — `corpus_v1` + `corpus_v2` | [`datasets_manifest.json`](https://huggingface.co/datasets/sanjuhs/positive-nn-experiments-corpora/blob/main/datasets_manifest.json) |

### Restore Datasets & Checkpoints Locally or in the Cloud

Run from inside `positive-nn-experiments/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 tokenizers==0.22.2 numpy==2.2.6 huggingface_hub

# Download full corpus_v1 + corpus_v2 datasets directly into place
hf download sanjuhs/positive-nn-experiments-corpora \
  --repo-type dataset \
  --local-dir .

# Download all 876 model checkpoints directly into their expected paths
hf download sanjuhs/positive-nn-experiments-checkpoints \
  --repo-type model \
  --local-dir .
```

To fetch a lighter subset (e.g. without `corpus_v2/cache/` and only Phase 1 & Phase 1.5 weights):

```bash
hf download sanjuhs/positive-nn-experiments-corpora \
  --repo-type dataset \
  --exclude "corpus_v2/cache/**" \
  --local-dir .

hf download sanjuhs/positive-nn-experiments-checkpoints \
  --repo-type model \
  --include "positive_lab/runs/phase1/**" \
  --include "positive_lab/runs/phase15/**" \
  --local-dir .
```

## Key Reports & Interactive Dashboards

- **Track 10 Hybrid, Scaled Sparse-Bipolar (`10.98M`) & Triton:** [TRACK_10_HYBRID_TRITON_REPORT.md](TRACK_10_HYBRID_TRITON_REPORT.md)
- **Tracks 7–9 GPU & CleanRail:** [TRACKS_7_9_GPU_REPORT.md](TRACKS_7_9_GPU_REPORT.md) · [EXPERIMENTS_SUMMARY.md](EXPERIMENTS_SUMMARY.md)
- **Overnight & Explorers:** [MORNING_REPORT.md](MORNING_REPORT.md) · [EXPERIMENT_NOTES.md](EXPERIMENT_NOTES.md) · [LAYER_EXPLORER.html](LAYER_EXPLORER.html) · [NAME_EXPLORER.html](NAME_EXPLORER.html) · [WORD_EXPLORER.html](WORD_EXPLORER.html)
- **Corpora:** [CURRICULUM.md](CURRICULUM.md) · [corpus_v1/PREVIEW.md](corpus_v1/PREVIEW.md) · [corpus_v2/README.md](corpus_v2/README.md)
- **Phase 0:** [positive_lab/runs/phase0/README.md](positive_lab/runs/phase0/README.md) · [index.html](positive_lab/runs/phase0/index.html)
- **Phase 0.5:** [positive_lab/runs/phase05/README.md](positive_lab/runs/phase05/README.md) · [index.html](positive_lab/runs/phase05/index.html)
- **Phase 1:** [positive_lab/runs/phase1/README.md](positive_lab/runs/phase1/README.md) · [index.html](positive_lab/runs/phase1/index.html)
- **Phase 1.5:** [positive_lab/runs/phase15/README.md](positive_lab/runs/phase15/README.md) · [index.html](positive_lab/runs/phase15/index.html)
- **Legacy Scaling & Colab L4:** [PHASE_2.md](PHASE_2.md) · [RUN_STATUS.md](RUN_STATUS.md)

## Running Tests

```bash
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -B -m unittest discover -s positive_lab -t . -p 'test_*.py'
.venv/bin/python -B -m unittest discover -s curriculum -t . -p 'test_*.py'
```
