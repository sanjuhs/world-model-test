# Will trained Qwen3-8B weights fit the narrow reducer?

**4,145 of 4,160 sampled rows fit. The other 15 rule out using the 36-bit local and 41-bit ring design unconditionally with this quantizer.** One failed row passes all eight of its local stripe checks individually. Choosing a common base offline across the whole output row matters.

[Projection totals](summary.csv) · [Layer statistics](projections.csv) · [Width trade-off](thresholds.csv) · [Run record](provenance.csv) · [Narrow hardware](../narrow/README.md)

| Matrix | Sampled rows | Failed span ≤5 | Largest span |
|---|---:|---:|---:|
| Attention Q, K, V, O combined | 2,304 | 0 | 4 |
| MLP gate | 576 | 14 | 7 |
| MLP up | 576 | 1 | 6 |
| MLP down | 576 | 0 | 4 |
| Output head | 128 | 0 | 2 |

Eight gate rows and one up row failed in layer 2. Six more gate rows failed in layer 3. Layer numbering starts at zero. The row pass fraction is 99.639%. Expanding each sampled fraction by the number of weights in its matrix gives **99.377% estimated MAC coverage** over these projection types, assuming one use of each weight. This weighting compensates for sampling as many rows in a small K matrix as a large gate matrix. The 16 adjacent rows in a sample may be correlated. A single block per tensor gives little evidence about rare exceptions elsewhere. The observed fraction cannot establish a safe hardware limit or justify multiplying system power by a coverage rate.

## Options to test

* **Preserve this W4 model exactly.** Scan all rows at conversion and provide a wider fallback. A span of 7 accommodates this sample with 38 local and 43 ring bits for up to 192 blocks per row. Only the [36/41 and full-width circuits](../narrow/README.md) have power estimates here. The threshold table derives signed widths from one sign bit plus the bit length of `blocks × 65536 × 2047 × 2^span`. The full model might need more.
* **Change the W4 conversion.** For each row, raise any small scale to the lowest normal binary16 value whose biased exponent is the row maximum minus five, then requantize the affected block. No change is required if the minimum permitted effective exponent is one or lower. This forced every sampled row into range and changed 423 of 339,968 blocks (0.124%). Across the sample, relative weight error ‖W − W₄‖₂ / ‖W‖₂ moved from 0.112045198 to 0.112045227. That aggregate can hide errors in individual channels. Test the complete converted model against the original W4 baseline for task accuracy before trading away the fallback.

## What was sampled

The [pinned Qwen3-8B release](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) is public under [Apache 2.0](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/LICENSE). Its [configuration](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) has 36 layers, 4,096 hidden channels and 12,288 intermediate channels. These dimensions differ from the synthetic workload used in the system estimates. We sampled ordinary BF16 weights from the [indexed shards](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/model.safetensors.index.json). This is a new local quantization experiment.

[The sampler](sample.py) selects one uniformly random aligned 16-row block per projection per layer and one per eighth of the output vocabulary for the head, using seed 661367. Each row includes **every input column**. The sample contains 21,757,952 weights, 0.2875% of the 7,568,097,280 weights in these 253 matrices. Embeddings, normalization, attention over the cache and other operations are excluded. We ran no inference or new timing or power simulation in this study.

For each contiguous 64 weights along a row, compute `max(abs(weight))/7` in FP64, round the scale once to binary16, divide by the stored scale, round to nearest even and clip signed weights to −7…7. A zero scale reconstructs zeros. The [narrow guard](../narrow/eligibility.py) uses the binary16 biased exponent with zero and subnormal scales mapped to effective exponent one. The row passes when maximum minus minimum is at most five. In [projections.csv](projections.csv), `span0` through `span29` count complete rows by that difference. The failed rows split into `local_only` (all stripes would pass separately) and `local_failed` (at least one fails). Squared errors and norms sum over sampled weights, without matrix expansion. Exactness concerns the sum of the selected quantized products. The original BF16 weights already changed at quantization.

## Verification and reproduction

Run `python3 -B test_sample.py` for seven offline checks including a second quantizer, manufactured counterexamples, byte-range guards and all summary totals. Run `python3 -B summarize.py` to rebuild both summaries from the retained per-matrix aggregates.

To repeat the network sample, run `python3 -B sample.py` first. This run used Python 3.12.13, NumPy 2.2.6 and curl 8.14.1. Anonymous requests follow the [safetensors range method](https://huggingface.co/docs/safetensors/en/metadata_parsing). The sampler requires curl ≥8.4.0, disables user curl configuration, caps each download, checks HTTP 206 and exact Content-Range for each shard request and reserves at most 48,000,000 bytes across attempts. The recorded run received 43,605,184 response-body bytes including metadata, with no retries. The plan digest identifies the ordered range list. It does not authenticate the shard contents. Only aggregate statistics and provenance are written. No checkpoint, quantized block, individual scale, temporary URL or credential is needed on disk.
