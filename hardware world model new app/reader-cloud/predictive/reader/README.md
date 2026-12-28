# Storage-only reader endpoints in predictive 7 nm

[Endpoint pairs](pairs.csv) · [Block power](power.csv) · [Timing](timing.csv) · [Bridge](bridge.csv) · [Gate replay](audit.csv) · [Faults](faults.csv) · [Checks](test_reader.py)

At 500 MHz, **one 32-lane group uses 0.890 mW** on the modeled digital rails for random traffic at the 196-cycle cadence. The transmitter uses 0.238 mW and the receiver 0.652 mW. Clocked idle costs 0.213 mW for both. This estimate covers fixed framing, mask handling, parity, registers, local clock trees and specified output loads. It excludes the ROM, analog serialization and sampling, removable channel, clock generation, power conversion, bridge and inference. The storage side performs no inference.

## Timing-qualified estimates

The [fixed-frame RTL](../../reduction/fixed/reader.v) and [idle gating](../../idle-reader/transform.py) were remapped to [ASAP7 7.5-track RVT](../README.md). The table uses the unbuffered TX at an assumed 2 fF per serializer input, and RX `both` at 30 fF per bridge output. Values are TT at 0.70 V and 25 °C. Quantized traffic here is synthetic and correlated.

| Cadence | Useful Gb/s | Random mW | Quantized mW | Random total pJ/bit | Random above idle pJ/bit |
|---|---:|---:|---:|---:|---:|
| 138 clocks | 63.072 | 1.1713 | 1.1510 | 0.01857 | 0.01519 |
| 196 clocks | 44.408 | 0.8897 | 0.8757 | 0.02004 | 0.01523 |

At 196, three 138-cycle frames precede 174 empty clocks. At 138, frames are continuous. Each active window after warmup accepts 12 × 136 × 128 = 208,896 payload bits in 4,704 or 3,312 ns, including scales. Use total power at the matching duty, or add the idle floor once to incremental pJ/bit times payload Gb/s. For example, 72 such pairs at 196 cost 64.06 mW on the two rails combined before omitted costs.

* **Idle gating depends on traffic.** Sixteen gates each control 16 flops across both data and parity banks. At 30 fF the ungated RX consumes 0.2581 mW quiet, 0.6500 mW at 196 random and 0.8190 mW at 138 random. The gated version costs 0.0447, 0.6516 and 0.9017 mW. Use the ungated variant for sustained continuous transfers. The [power tables](power.csv) include parity-only gating too.
* **Output loads matter.** At 196 random, 20/30/45/100 fF on each RX output puts the pair at 0.834/0.890/0.973/1.273 mW. The 100 fF case compares with 1.871 mW for the [55 nm TX73](../../reduction/phy/power.csv) plus 4.785 mW for the [55 nm hboth16 RX](../../idle-reader/README.md). These are independent library, voltage and layout runs. A storage chip that stays on 55 nm must keep its own TX price.
* **TX proximity is essential.** The unbuffered TX passes at 2 and 5 fF. At 20 fF its slow corner has 14 rule violations despite positive slack. At 45 and 100 fF it also fails. A buffered TX passes through 100 fF. Pricing that version at 20 fF with the 30 fF RX gives 1.090 mW at 196 random. These loads are distinct from receiver inputs on the far side of the analog link.

## Boundaries to verify on hardware

[Constraints](block.sdc) use 50/20 ps setup/hold uncertainty. OpenROAD screened TT, SS 0.63 V at 100 °C and FF 0.77 V at 0 °C. The 2 fF TX has 684.8/31.9 ps worst setup/hold slack with 300–400 ps inputs and half-cycle output deadline. The 30 fF gated RX has 110.0/15.0 ps worst setup/hold slack and 75.5 ps minimum gate-enable margin. At 20 fF hold falls to 9.75 ps.

* RX phase-zero inputs arrive at 270–430 ps plus 500 ps per successive phase, with 5–50 ps slew. The [guard sweep](guard.csv) extended the latest arrival to 500 ps and slew to 100 ps. All 75 cases pass for `both`, with worst setup 37.5 ps. The parity-only variant fails FF by 1.06 ps at the extreme. The [RX input load](inputs.csv) peaks at 7.18 fF on phase zero. The analog sampler must drive this capacitance within those windows.
* The selected RX launches to the bridge in 235–623 ps with 21.3–89.3 ps slew. That exceeds the original 25–250 ps range on the fast side. [Rechecking the local bridge](bridge.csv) at 10–300 ps with 200–1,050 ps arrivals gives 513.2/21.5 ps worst setup/hold. At 5–350 ps, each corner reports 144 violations. [Bridge input loads](loads.csv) peak at 15.157 fF on valid, leaving 14.843 fF of the 30 fF budget for additional wiring. The budget includes that wiring once. No joined route establishes its propagation delay, actual skew or crosstalk.
* [Activity](activity.csv) comes from zero-delay gate replay through a [behavioral four-phase channel](../../digital/front.sv). Each gated branch has 1,644 active rises and zero quiet rises. All activity pins were annotated. A virtual 2 ns reference preserves VCD clock activity. The 20–45 fF switching delta independently matches transition counts within 2 nW. The four replay pairings agree on [430 fault tests](faults.csv) each. XOR accepts two corrupted cases, a repeated same-column flip and a word swap. Require stronger integrity before use.

## Reproduce

Run `python3 -B test_reader.py` for offline CSV checks. For the full flow prepare the [pinned libraries](../manifest.json) and [local bridge layout](../physical/README.md). Set ASAP to the absolute platform cache, BRIDGE to the absolute bridge/local directory containing opt.odb and block.sdc, and OR_BIN to the OpenROAD executable. Use Python 3.12, Yosys c12172f, OpenROAD dcf3613 and Icarus Verilog 13.0.

```sh
export ASAP BRIDGE OR_BIN
sh run.sh
```

[The script](run.sh) prints an external scratch path, builds five [gate netlists](netlists.csv), checks four pairings, measures power and timing, and regenerates these tables. Placement, clock trees, global routing and estimated parasitics are included. Missing RC drivers are unused clock-balancing outputs. Detailed routing, extracted glitches, process variation, IR drop and physical signoff are outside this predictive study.
