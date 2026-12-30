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

Start with the [paired review and replay instructions](track11_review/README.md). They cover the six public checkpoints, seven checksummed inputs and offline arithmetic checks. The [historical report](TRACK_11_REAL_ENGLISH_REPORT.md) retains the original sweeps and [saved runs](positive_lab/runs/track11/).

### Building a new corpus

The original archives omit the full corpus and tokenizer hash. The [current builder](curriculum/real_corpus.py) pins TinyStories, FineWeb-Edu and GSM8K revisions. It records the tokenizer hash, document hashes and offsets, split rules, excluded cross-split duplicates and shard checksums. It compares case-folded text with whitespace collapsed. Related passages and answers expressed in different words can still cross splits. Externally supplied tokenizers have independent provenance.

This optional command streams substantial data. Use a fresh destination. Omit `--tokenizer` to fit a new vocabulary on training documents, which can change the meaning of the token IDs.

```bash
python -m pip install datasets
python -B -m curriculum.real_corpus --tier med250 --max-edu-scan 1000000 \
  --tokenizer track11_review/tokenizer_32k.json --out-dir curriculum/real_corpus/med250
```

Check the actual counts and hashes against the [archived manifest](positive_lab/runs/track11/real_corpus_med250_manifest.json). A scan limit can leave nonempty shards below their target. Keep the exact generated manifest alongside checkpoints. The reviewed prefixes are sufficient only for the replay tools.

### New experiments

- Pass `--corpus-dir curriculum/real_corpus/med250` to both `python -m positive_lab.track11_train` and `python -m positive_lab.track11_eval`. Both default to the smaller smoke corpus. Use `--help` for run settings. Use a fresh `--out-dir` or `--tag` for training and a new `--out` path for evaluation.
- Compare `--arm t11_signed_relu_50m` with `--arm t11_semi_swiglu_50m` under identical settings. The trainer draws all sequences for an optimizer step before splitting the batch. Logs include validation history, skipped steps and gate saturation. With `--save-every N`, the trainer writes periodic weights and a rolling `<run>.resume.pt`. Restart with the same configuration, runtime, source files and manifest using `--resume-from PATH`. Historical weights lack optimizer state.
- Compare models on identical validation windows with the same context length and total window count. The evaluator records offsets, baseline window losses, ranked units, per-window loss changes, precision and checksums. Legacy checkpoints cannot prove their original corpus identity. Use `--split val` to choose a dose. A held-out evaluation requires a single positive dose, for example `--split test --doses 512` if 512 was fixed in advance. The test path rejects sweeps and exploratory SAE/RMU. A split label alone cannot establish that a test was used only once.

### Resuming on a different CUDA GPU

Set `--save-every` when starting training. Copy the rolling `.resume.pt` to persistent storage before releasing the VM. The default interval is zero, which disables restart files. A final or numbered weights file lacks the optimizer and sampler state required to resume.

For example, start a run on a T4 with the following command.

```bash
python -m positive_lab.track11_train --device cuda --arm t11_semi_swiglu_50m \
  --corpus-dir curriculum/real_corpus/med250 --steps 1200 --save-every 100 --out-dir runs/t4
```

On the new GPU, restore the corpus and snapshot, then repeat the same training options. Use a fresh output directory to preserve the original snapshot.

```bash
python -m positive_lab.track11_train --device cuda --arm t11_semi_swiglu_50m \
  --corpus-dir curriculum/real_corpus/med250 --steps 1200 --save-every 100 --out-dir runs/l4 \
  --resume-from runs/t4/t11_semi_swiglu_50m_s101.resume.pt --allow-gpu-change
```

Keep the original total step count, batch size, gradient accumulation, seed, model, corpus, Python major/minor version and PyTorch build. Use the same source files on both machines. For runs started before this feature, the [compatibility file](positive_lab/track11_resume_compat.json) permits one specific upgrade from the trainer in `89757fb` during a GPU change. Copy that file along with the package. Ordinary `--resume-from` still requires an exact match.

Training continues at the next step with the saved weights, optimizer, curriculum, sampler and RNG states. With automatic mixed precision, moving from FP16 to BF16 disables gradient scaling. The reverse move starts a fresh scaler. FP16 to FP16 retains the old scale. **Numerical results can diverge after a move.** The trainer warns and records each move in `progress.gpu_changes` in restart files and `meta.gpu_changes` in weights and result JSON. Throughput is cumulative across GPUs.

## Key Reports & Interactive Dashboards

- [Paired validation and replication plan](track11_review/README.md) · [Earlier audits and synthetic sampling](EARLIER_REVIEW.md)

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
