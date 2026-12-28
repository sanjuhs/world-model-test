[Optimization study](../README.md) · [Benchmark generator](benchmark.py) · [Raw timings](metal.csv)

# A local 8.03B execution check

I timed the single-stream decode kernels on an Apple M4 Pro using llama-bench build 9620 (57fe1f07c), Metal and Flash Attention. The [generator](benchmark.py) creates an untrained dense graph with **8,030,261,248 parameters**. It uses 32 layers, width 4,096, FFN 14,336, 32 query heads, 8 KV heads and separate 128,256-row embedding and output matrices. Seeded random Q4_0 blocks each contain 32 nibbles and one FP16 scale. The norms are ones. Only the benchmark harness and timing data are retained.

| Starting depth | KV type | Mean generation tokens/s | Sample standard deviation |
|---:|---|---:|---:|
| 0 | FP16 | 17.40 | 0.53 |
| 2,048 | FP16 | 15.58 | 0.61 |
| 2,048 | Q8_0 | 18.61 | 1.83 |

These are three repetitions of 128 generated positions per setting. Other engineering jobs ran concurrently. The hardware was neither isolated nor power-instrumented. The results give a local execution check only. Run isolated longer trials before attributing the difference to KV quantization. The graph produces no meaningful language. An inference implementation looks up only a small part of the embedding matrix, and this graph's 4.518 GB tensor size and scale grouping differ from the 4.25 GB scheduling case. No GPU result feeds the 55 nm power calculation.

## Repeat

Use Python 3.12 with NumPy 2.2.6 and gguf 0.17.1 in a separate environment, llama-bench on PATH, and at least 5 GB of temporary disk space. The script constructs and removes the GGUF in a temporary directory. The full run replaces the CSV. Use the smoke mode to time one trial without replacing it.

```sh
python benchmark.py --smoke
python benchmark.py
```
