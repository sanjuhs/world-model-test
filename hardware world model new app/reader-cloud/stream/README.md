# Sending weights straight to multiply–accumulate units

[Study](../README.md) · [Wire format](../digital/reader.v) · [Functional checks](verification.csv) · [Stalls](stress.csv) · [Arithmetic power](power.csv) · [Clock crossing](bridge.csv)

**A stream of weights can bypass the tile SRAM if activations arrive on time.** One 32-wire receiver feeding three slower engines computed 768 correct scaled dot products from 49,152 MACs in 1,644 wire cycles, or 14.95 GMAC/s at a nominal 500 MHz. The SRAM saving comes with new costs. The scaled arithmetic and 3-way handoff together cost an estimated 37.87–38.82 mW per 32 wires. The handoff still misses slow-corner timing. These are simulations of logic and cell activity.

## What ran through the design

The [testbench](tb.sv) connects the actual digital TX to RX over an ideal registered 128-bit link and drives [stream.v](stream.v) from RX outputs. Each beat represents four serial bits per lane. The TX inserts one comma per 136 payload beats and escapes collisions. Each logical frame has eight blocks. A block starts with eight nonnegative FP16 scales, then sends 16 beats of 32 signed W4 weights. Each beat broadcasts four signed 8-bit activations across eight rows. Thus one frame carries 4,096 MACs and 64 scales, taking at least 137 clocks. Busy beats require 32 fresh activation bits per clock.

An 18-bit signed accumulator holds a 64-element subtotal, including the +65,536 extreme. One shared pipeline multiplies each subtotal by its own scale's significand. It emits eight results over eight cycles as signed 29-bit integers times 2^(exponent − 25). Zero and subnormals work, while a set sign bit, infinity or NaN aborts. [The independent oracle](vectors.py) unpacks binary16 values with Python and checks exact dyadic products. The first output appears seven clocks after the last weight beat, or nine in the retimed version. A reducer still has to combine scaled subtotals and apply activation scaling and rounding.

Two 128-bit fall-through registers absorb activation delays. The wire cannot wait. Overflow, bad frame position, invalid scale or a signalled RX error asserts sticky fault. Results are provisional until the 64th result asserts commit. Abort requires system logic to discard uncommitted work, reset and restart at a frame boundary. The testbench checks the output contract. Replay storage, the reducer, timeout detection and the always-ready sink are external. One injected payload flip **silently changed a result and still committed**. Neither sync escaping nor the MAC provides a CRC.

## How easily does it stall?

One unavailable activation cycle per frame fits the comma gap. Two consecutive misses require another idle slot per frame. Three consecutive misses mid-frame overflow even with four extra slots between frames. [The queue model](stress.py) runs 128 trials of 128 frames per random condition with no escapes. With independent activation stalls at 0.1% per opportunity, 8 of 128 trials overflowed. At 0.5%, all 128 overflowed and the median run received just 18.5 complete frames before failure. The table leaves sustained throughput blank where any trial failed. Model trials count input frames, including work still in flight. The experiment does not model retries. A production controller needs guaranteed activation service or credits before launching a frame.

## What limits the rate?

OpenROAD placed each engine, built clocks, ran global routing and estimated wire RC. Timing below is setup / hold slack in ns. The 500 MHz tests exercise the target of 2 Gbit/s per wire. Power at failing corners describes offered traffic only.

| Implementation | MHz | Typical | Slow | TT random / correlated / quiet mW |
|---|---:|---:|---:|---:|
| First pass | 500 | −1.180 / +0.029 | −4.378 / −0.007 | 31.33 / 29.86 / 15.76 |
| Retimed | 500 | −0.479 / +0.020 | −3.152 / −0.033 | 31.25 / 30.50 / 17.17 |
| Six clock gates | 500 | −1.785 / −0.179 | −5.393 / −0.312 | 35.69 / 34.63 / 18.03 |
| Retimed | 250 | +1.521 / +0.020 | −1.152 / −0.033 | 15.63 / 15.25 / 8.58 |
| Slow-corner repair | 200 | +2.519 / +0.041 | +0.039 / +0.031 | 12.51 / 12.21 / 6.87 |
| Wider RX window | 181.82 | +1.920 / +0.021 | +0.059 / +0.011 | 11.38 / 11.10 / 6.24 |
| Three-way candidate per engine | 166.67 | +2.420 / +0.021 | +0.559 / +0.011 | 10.43 / 10.18 / 5.72 |

The first timing bottleneck ran through queue state and the activation handshake. Registering operands, clearing accumulators during metadata, splitting the scaled carry and reducing fault fanout improved timing. The gated variant moves drain cancellation by one cycle and uses six integrated clock gates for 760 registers. Clock imbalance and hold repair erased its benefit. The ungated 34,673 µm² repaired engine passes setup, hold and pin limits at all three corners at 200 MHz with 100–350 ps input delays and no clock uncertainty. At the same frequency adding 50/20 ps setup/hold uncertainty and widening RX arrival to 100–1,500 ps makes slow setup miss by 441 ps. The last two rows use this wider window. The positive 11 ps slow hold slack is small.

## Three engines per receiver

[Stripe generation](stripe.py) interleaves three logical words round-robin at the source. Three physical frames carry three logical frames. [The handoff](bridge.v) advances the destination only on accepted payload, including across physical boundaries, and regenerates each logical start locally. It uses three 128-bit fast holding registers, three 128-bit slow staging registers and toggle and counter logic. Each destination is written at most once every three input cycles. The clocks must be related and locked. The 6 ns slow clock rises 1 ns after a 2 ns fast clock edge. A synchronized reset sequence is assumed. Loss of frequency lock can lose words.

[The integrated replay](three.sv) covers all three launch offsets, with independent frame positions taken from the same archives. Random and correlated each take 1,644 cycles for 12 physical frames. The mixed edge case adds eight escapes. Each replay checks 768 scaled results and every commit. A mid-frame abort propagates to all three engines. The mixed case and abort also passed using the routed bridge and all three engine netlists with RTL TX/RX. All gate tests are functional zero-delay tests.

- The [RX output sweep](arrival.csv) gives 212–757 ps before additional wiring. [Bridge constraints](bridge.sdc) assume 200–850 ps, a 5 fF output load and 100–1,500 ps available arrival window at the engines. No shared physical routing or joint clock tree was built.
- The 8,316 µm² base bridge passes TT by only +10 / +53 ps. SS fails by 931 / 125 ps and has 82 pin violations. A further SS repair reduces the SS setup miss to 187 ps and clears hold, but TT and FF then miss setup too. Even assuming reset arrives by 500 ps leaves a 95 ps SS failure.
- The base bridge draws 7.531 / 7.339 / 4.719 mW at TT. Add it once to three 6 ns engines to get 38.816 / 37.868 / 21.889 mW. The two busy cases correspond to 2.597 / 2.533 pJ per MAC before TX, RX, memory, analog, global clock generation or output reduction. This replaces both the old weight buffer and old MAC term. It leaves no basis for subtracting the full SRAM bill while keeping only the previous arithmetic cost.

## Reproduce

Use Python 3.10+, Icarus and vvp for the offline checks. Run from this directory.

```sh
sh verify.sh
python3 -B -m unittest test_stream -v
```

The [full flow](run.sh) and [bridge flow](bridge.sh) also require the [reader toolchain](../../reader-prototype/digital/README.md). Set `READER_PDK` to the external cache and `OR_BIN` to OpenROAD. Both runners print build directories and fetch only pinned libraries. To repeat the joint gate tests, give the bridge runner `STREAM_GATES` set to the first runner's absolute `pipeline/repaired/gates.v` path.

```sh
sh run.sh
sh bridge.sh
```

The arithmetic power window spans 274 cycles after warmup, or 8,192 active MACs. The bridge spans 822 fast cycles for active power. The quiet cases keep clocks running. TT uses 1.2 V at 25 °C, SS 1.08 V at 125 °C and FF 1.32 V at −40 °C. Every gate pin was annotated from VCD. The 118 missing parasitic drivers on the repaired engine are unused clock balancing outputs. Cell power and estimated global wire RC omit post-route glitches, supply droop, actual loads and physical signoff. The [archived synthetic weights](../../experiments/data/slice_payloads.csv), generated binary16 scales and uniform signed activation bytes do not establish trained-model accuracy or workload power.
