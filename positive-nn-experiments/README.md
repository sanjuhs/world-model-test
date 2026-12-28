# Positive NN experiments

Start with the [project overview and Python setup](../README.md#quick-start). Run the commands below from `positive-nn-experiments/` with that environment active.

## Running tests

The full suites replay archived studies. In a clean checkout, use [restore_artifacts.py](restore_artifacts.py) to fetch the test inputs from Hugging Face (168 files, 695 MiB including files already in Git). It requires `curl`, checks pinned manifests and SHA-256 hashes, and stops on conflicting local files. Generate the remaining v3 data locally.

```bash
python -B restore_artifacts.py
python -B -m curriculum.corpus_v3 --build
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0
python -B -m unittest discover -s positive_lab -t . -p 'test_*.py'
python -B -m unittest discover -s curriculum -t . -p 'test_*.py'
```

The reference environment uses Python 3.12, PyTorch 2.8.0, NumPy 2.2.6 and tokenizers 0.22.2. Some archive checks compare the exact runtime version string, including PyTorch build suffixes. CUDA tests skip automatically on CPU hosts.

Run the separate launcher regressions with `python -B tests/test_regression.py`. They simulate cloud operations in a temporary directory.

## Restoring the archives

Use `python -B restore_artifacts.py --full` to fetch both complete manifests instead of the test subset. The script keeps the original paths and verifies existing files. The two manifests cover about 5 GiB in total.

| Archive | Pinned inventory | Contents |
|---|---|---|
| [Corpora](https://huggingface.co/datasets/sanjuhs/positive-nn-experiments-corpora) | [datasets_manifest.json](https://huggingface.co/datasets/sanjuhs/positive-nn-experiments-corpora/blob/6797aa728bf51492dee1d212d53df30ea54d67d1/datasets_manifest.json) | 112 files for v1 and v2, including source verification data |
| [Earlier checkpoints](https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints) | [checkpoints_manifest.json](https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints/blob/d5130f1a00e58a382bc1fee917b4163d35b42876/checkpoints_manifest.json) | 876 PyTorch checkpoints |

To download only the Phase 1 and 1.5 checkpoints with the Hugging Face CLI, use these filters to keep unrelated files out of the checkout.

```bash
python -m pip install huggingface_hub
hf download sanjuhs/positive-nn-experiments-checkpoints \
  --revision d5130f1a00e58a382bc1fee917b4163d35b42876 \
  --include 'positive_lab/runs/phase1/*.pt' --include 'positive_lab/runs/phase15/*.pt' \
  --local-dir .
```

## Track 11

The [report](TRACK_11_REAL_ENGLISH_REPORT.md) summarizes the [saved runs](positive_lab/runs/track11/). The [six 50M checkpoints](https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints/tree/d5130f1a00e58a382bc1fee917b4163d35b42876/track11/checkpoints_50m) are separate from the earlier manifest.

```bash
python -m pip install huggingface_hub
hf download sanjuhs/positive-nn-experiments-checkpoints \
  --revision d5130f1a00e58a382bc1fee917b4163d35b42876 \
  --include 'track11/checkpoints_50m/*.pt' --local-dir .
```

The published archives omit the original 32k tokenizer and token shards. To build a new corpus from TinyStories, FineWeb-Edu and GSM8K, run the following in a fresh environment with the project dependencies. This streams substantial data and trains a tokenizer.

```bash
python -m pip install datasets
python -B -m curriculum.real_corpus --tier med250 --max-edu-scan 1000000
```

The [builder](curriculum/real_corpus.py) streams unpinned upstream revisions. Compare shard hashes with the [saved manifest](positive_lab/runs/track11/real_corpus_med250_manifest.json) before interpreting new scores. A different tokenizer can assign different IDs to the same words, making the saved weights incompatible. The trainer and evaluator default to the smaller smoke corpus. Pass `--corpus-dir curriculum/real_corpus/med250` to target the larger build. Set `PYTHONHASHSEED=0` before starting Python for repeatable sampling in new evaluations.

## Key Reports & Interactive Dashboards

- [Track 11 real-English scaling](TRACK_11_REAL_ENGLISH_REPORT.md) · [Track 11 run data](positive_lab/runs/track11/)
- **Track 10 Hybrid, Scaled Sparse-Bipolar (`10.98M`) & Triton:** [TRACK_10_HYBRID_TRITON_REPORT.md](TRACK_10_HYBRID_TRITON_REPORT.md)
- **Tracks 7–9 GPU & CleanRail:** [TRACKS_7_9_GPU_REPORT.md](TRACKS_7_9_GPU_REPORT.md) · [EXPERIMENTS_SUMMARY.md](EXPERIMENTS_SUMMARY.md)
- **Overnight & Explorers:** [MORNING_REPORT.md](MORNING_REPORT.md) · [EXPERIMENT_NOTES.md](EXPERIMENT_NOTES.md) · [LAYER_EXPLORER.html](LAYER_EXPLORER.html) · [NAME_EXPLORER.html](NAME_EXPLORER.html) · [WORD_EXPLORER.html](WORD_EXPLORER.html)
- **Corpora:** [CURRICULUM.md](CURRICULUM.md) · [corpus_v1/PREVIEW.md](corpus_v1/PREVIEW.md) · [corpus_v2/README.md](corpus_v2/README.md)
- **Phase 0:** [positive_lab/runs/phase0/README.md](positive_lab/runs/phase0/README.md) · [index.html](positive_lab/runs/phase0/index.html)
- **Phase 0.5:** [positive_lab/runs/phase05/README.md](positive_lab/runs/phase05/README.md) · [index.html](positive_lab/runs/phase05/index.html)
- **Phase 1:** [positive_lab/runs/phase1/README.md](positive_lab/runs/phase1/README.md) · [index.html](positive_lab/runs/phase1/index.html)
- **Phase 1.5:** [positive_lab/runs/phase15/README.md](positive_lab/runs/phase15/README.md) · [index.html](positive_lab/runs/phase15/index.html)
- **Legacy Scaling & Colab L4:** [PHASE_2.md](PHASE_2.md) · [RUN_STATUS.md](RUN_STATUS.md)
