# Positive NN Experiments

Experimental codebase, curricula, unit tests, interactive offline explorers, and verified validation reports for strictly nonnegative, completely positive (CP), and semi-nonnegative language models.

## Public Model Weights (Hugging Face)

All **876 `.pt` checkpoints (`3.71 GiB`)** are publicly hosted on Hugging Face with full SHA-256 verification:

- **Public Repo:** https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints
- **Manifest:** https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints/blob/main/checkpoints_manifest.json

### Restore Checkpoints Locally or in the Cloud

Run from inside `positive-nn-experiments/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 tokenizers==0.22.2 numpy==2.2.6 huggingface_hub

# Download all 876 checkpoints directly into their expected paths
hf download sanjuhs/positive-nn-experiments-checkpoints \
  --repo-type model \
  --local-dir .
```

To fetch only a subset (e.g. Phase 1 & Phase 1.5):

```bash
hf download sanjuhs/positive-nn-experiments-checkpoints \
  --repo-type model \
  --include "positive_lab/runs/phase1/**" \
  --include "positive_lab/runs/phase15/**" \
  --local-dir .
```

## Key Reports & Interactive Dashboards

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
.venv/bin/python -B -m unittest discover -s positive_lab -p 'test_*.py'
.venv/bin/python -B -m unittest discover -s curriculum -p 'test_*.py'
```
