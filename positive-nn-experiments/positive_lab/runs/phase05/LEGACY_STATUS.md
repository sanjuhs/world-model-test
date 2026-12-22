# Legacy training status

Verified locally on 22 December 2026 at 13:48 IST. This note covers the separate Thread 1 runs. Their measurements do not enter the Phase 0.5 decisions.

## Fresh v2 continuation

All three seed-101 training processes were suspended with SIGSTOP after verifying the 30M validation records against the saved stage-six checkpoint hashes. The jobs retain their in-memory state. The dependent seed queues are waiting. The common saved checkpoint is at 30,002,150 targets per model. No 40M or 50M checkpoint was recorded for these runs.

| Model | 30M v1 overall PPL | 30M v1 prose PPL | Last logged targets into the next block |
|---|---:|---:|---:|
| [C](../phase2/fresh/C_101/validation.json) | 125.37 | 29.60 | 1,244,629 |
| [tied_B](../phase2/fresh/tied_B_101/validation.json) | 101.85 | 28.53 | No logged step |
| [signed](../phase2/fresh/signed_101/validation.json) | 98.58 | 12.57 | 2,517,527 |

C and signed had started the next block by the time of the pause request. Their partial progress is excluded from the matched result. The [local pause record](legacy_pause.json) contains process IDs, commands, timestamps and checkpoint hashes. A process ID can be reused. Verify the command and stopped state before any future resume. No automatic resume was arranged here.

## Earlier width pilot

The already-running seed-101 width comparison completed its last three-model stage and exited. Each final checkpoint trained on 10,001,748 v1 targets. These are the original growing architectures. They do not measure width scaling for the new fixed-depth models.

| Legacy model | PPL at 64 | PPL at 128 | Prose PPL at 64 | Prose PPL at 128 |
|---|---:|---:|---:|---:|
| [C](../phase2/width128/C_paired.json) | 82.68 | 67.83 | 39.79 | 32.75 |
| [tied_B](../phase2/width128/tied_B_paired.json) | 75.71 | 64.93 | 40.42 | 32.43 |
| [signed](../phase2/width128/signed_paired.json) | 50.59 | 35.46 | 16.62 | 12.31 |

The independent validation monitors can continue to read saved checkpoints. They do not launch training.
