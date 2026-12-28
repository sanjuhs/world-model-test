[Gallery](../README.md) · [Capacity and bandwidth](capacity-and-bandwidth.md) · [Reader proposal](reader-proposal.md)

# A different model without buying a different computer

A voice notebook, kitchen timer and bedside reminder could share one electronics platform. The next question was whether the *model* could have its own physical format. The CD contributed the form and the gesture. There is no motor, laser, optical encoding or mesh dependency. The disc sits still against an aligned contact array.

## What the user does

1. Press eject. Stop scheduling reads, finish or discard the in-flight token and quiesce the bus. Cut disc power before releasing the latch.
2. Lift the cartridge, match the replacement's orange tab to the keyed recess and close the lid. Check seating and continuity at safe detection levels before enabling the full supply.
3. Identify the disc. Check its format, tensor layout, integrity, quantization scheme, architecture revision and memory requirements. Reject unsupported media with an explanation and allow safe ejection.
4. Load the schedule and compatible tokenizer or adapter. Invalidate the previous model's key/value (KV) cache, allocate fresh state and indicate ready. The player can retain text by choice and process it again. Old attention tensors cannot simply be carried across incompatible weights.

## Which silicon gets bought again?

| Part | Preferred storage-only design |
|---|---|
| Removable 120 mm disc | Frozen quantized base weights and read-only metadata. Mask-ROM tiles, address decode, sensing and I/O, including any necessary serialization. **No inference arithmetic.** |
| Permanent player | Matching distributed processor die or dies on the round board, link receivers, dequantization, matrix products, reductions, attention and sampling. Writable RAM holds activations, adapters, KV cache, working buffers and conversation state. |
| Interface | Keys and latch, spring contacts and pads, power and returns, clocks, control, alignment checks and data lanes. Separate logical banks from physical pin count. |

Small known-good dies could fill sectors of a carrier. That approach allows testing before assembly and avoids making the entire area depend on one enormous defect-free die. It also requires routing, assembly, redundancy and final test. Each frozen model revision has a mask and inventory cost. A bad base model may require replacing the media. Lid stiffness, flatness, insertion force, wear, ESD, cooling and heat under the hand are unresolved.

## Feed all processors on every layer

Split **each** large matrix across the banks. Assigning consecutive whole layers to different wedges would leave most wedges idle during sequential decode. For a matrix with 4,096 output rows and 512 banks, each bank supplies eight rows to its corresponding player lane. Broadcast the input vector within the player, compute eight dot products per lane and collect the outputs. Splitting columns instead would require partial-sum reduction. Pad or rebalance irregular shapes. Keep scales and zero points aligned to their blocks.

A shared model family can reuse operators and schedules while changing the weights. The manifest must describe row order, dimensions, block sizes, quantization, bank offsets, dependencies and supported operators. A new attention variant can require new firmware or silicon. A change of disc alone cannot make an unsupported operator execute.

## Comparisons worth keeping

- **Near-ROM arithmetic.** Put matrix engines beside the weights and exchange smaller vectors or partial results. This can remove most weight traffic from the connector. Each disc then carries more silicon, power delivery, heat and test cost. [ROMA](https://arxiv.org/html/2503.12988v1) explores integrated ROM and compute with writable SRAM for adapters and KV. Its evaluation does not characterize a detachable disc.
- **Programmable SSD.** Change models in flash without new masks. Stripe tiles across genuinely independent controllers and flash channels. Prefetch the next tile into one buffer while computing from the other. Four outputs sharing one constrained controller still share its ceiling. Even four controllers need sufficient upstream lanes, receiver bandwidth, scratch memory and compute. Buffering hides latency only if average supply keeps up.
- **Load once.** If writable memory can retain the entire model, read the disc once and decode from RAM. This changes both the economics and the energy comparison. The streaming proposal asks what happens without that full-size copy.

## Consolidated visual brief

Design a compact satin-silver hi-fi component with a clear smoked lid, rear hinges, a dial and an amber status LED. Show a stationary CD-sized solid-state model disc, an orange registration tab, gold lands and a matching contact bed. Use consistent proportions and hinge direction across a closed beauty shot, an open exchange by hand, an exploded stack and a macro cutaway of contact compression. Place the circular processor board beneath the reader and keep inference circuitry off the disc. Expose a wedge to show parallel paths. Use broad sectors to explain the early 32-bank idea. The later 512-bank study is a logical organization, not a requirement to draw 512 visible wedges.

For the portable sketches, preserve the tactile selection ritual in a white thumbwheel handheld, a blue cassette-style unit and a phone with a smaller model card. These explore different media sizes. The 120 mm capacity estimate applies only to the tabletop format.
