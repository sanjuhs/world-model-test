# Replacing a 55 nm arithmetic path with predictive 7 nm logic

[Project](../README.md) · [Physical timing and loads](physical/README.md) · [Gate replay](replay/README.md) · [Activity power](power.csv) · [Energy per MAC](cluster.csv) · [Player cases](player.csv) · [Tests](verify.sh)

**The first 7 nm result changes the power estimate substantially. It still misses 1 W.** At 152.56 tokens/s, the projected 8B input falls from **4.89–5.01 W to 2.05–2.11 W** if the arithmetic path moves to ASAP7 and the 55 nm reader and ROM estimates stay. Even assuming the aggressive reader and storage targets, it needs **1.43–1.44 W**. These are separately characterized blocks combined in a system model. No 7 nm mask ROM, analog link, complete physical player or trained-model throughput was demonstrated.

![Single-sequence input power for five sizes with 55 nm logic or predictive 7 nm logic](comparison.png)

## What the simulation replaces

ASAP7 is a research model from Arizona State University and ARM. ASU describes it as a predictive academic aid and explicitly excludes fabrication. See [ASU's description](https://asap.asu.edu/), the [OpenROAD kit and reference paper](https://github.com/The-OpenROAD-Project/asap7) and the [exact platform revision](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/511b116c6820eda13c7af5971b774710f8a7ff1a/flow/platforms/asap7). All results use the regular-threshold 7.5-track library. No geometric node scaling is used.

I remapped the [fused engine](../arithmetic/tree/README.md), exact local fold, 72-word serializer and gated bridge to that library. Each 32-wire group has nine engines, nine folds, one bridge and one serializer. One trio of 4,096-weight frames per group covers 12,288 weights at three positions, or **36,864 issued MACs**. Each frame includes scales, a mask and an XOR check. All logic stays in the player except the separate storage-side TX. The reader and the network outside these four blocks keep their earlier costs in this experiment.

| Block | TT random mW per copy | Clocked quiet mW | Increment per issued MAC, pJ |
|---|---:|---:|---:|
| Engine | 0.7771 | 0.1212 | 0.13163 |
| Fold | 0.2184 | 0.0378 | 0.03625 |
| Serializer | 0.1422 | 0.0587 | 0.00266 |
| Bridge | 0.9748 | 0.0890 | 0.02826 |

The engine and fold VCDs cover 8,192 issued MACs in 1,644 ns. The other windows cover four whole trios in 4,704 ns. Subtract clocked idle, multiply by duration and divide by the corresponding issued MACs. Those four prices sum to **0.19880 pJ/MAC** on random traffic. For the 196-cycle cadence, each group spends 7.811 mW including **1.579 mW** in clocked idle. The resulting 0.24918 pJ/MAC becomes 0.27345 pJ/MAC across the 48-group replies as idle time grows. The sum of cell areas is 0.02013 mm² per group, excluding whitespace, supply, routing channels and all other components.

## Same replies, new cost

The [substitution](cluster.py) keeps the [4,096 synthetic reply traces](../arithmetic/README.md), two proposals at 85% conditional acceptance, prefix of 2,048 tokens, 512-token output and 90% conversion. Reported powers are input averages. The ranges span synthetic quantized and random activity. Each group contributes 32 data contacts, with additional clocks, supplies, grounds and controls required.

| Model | Groups | Mean tokens/s | TT ASAP7 logic with 55 nm reader and ROM | TT ASAP7 logic with reader and ROM targets |
|---|---:|---:|---:|---:|
| 8B | 48 | 107.95–107.96 | 1.469–1.508 W | 1.040–1.047 W |
| 8B | 56 | 123.38 | 1.665–1.709 W | 1.170–1.178 W |
| 8B | 64 | 138.24 | 1.862–1.911 W | 1.303–1.312 W |
| 8B | 72 | 152.56 | 2.053–2.108 W | 1.432–1.441 W |
| 8B | 84 | 172.75 | 2.330–2.392 W | 1.617–1.628 W |
| 14B | 96 | 114.92 | 2.686–2.758 W | 1.849–1.862 W |

For the 55 nm reader column the entire old bridge, engine, fold and serializer charges are removed. For the target column the replaced allocation is 0.20 pJ/MAC plus 0.60 mW/group. The 1 mW/group reader allowance remains, together with the assumed 0.07 pJ/stored bit and 0.08 pJ/raw bit. The two schedules differ by an 8 ns clock wake per layer and head on the 55 nm reader. Both retain the earlier local SRAM, activation controller, 65-bit network and optimistic draft, KV and attention prices. Cross-voltage signaling, level shifters, SRAM attachment, power delivery, layout timing and signal integrity can add further cost.

At 48 groups the earlier goal estimate of **0.99584 W** includes 0.25765 W of replaceable logic. With random activity the substitute is 0.22429 W dynamic plus 0.08423 W clocked idle. The new total is **1.04671 W**. Even granting clock stops for these blocks between passes and during filling gives 1.02097 W. The slow process, 0.63 V, 100 °C corner gives 0.99344 W if only these logic costs change. The fast process, 0.77 V, 0 °C corner gives 1.13950 W. A simultaneous process, temperature and voltage change cannot establish a voltage-only saving. Treat this as sensitivity, with no demonstrated trim or yield.

## Validation and failed cases

- [Physical runs](physical/README.md) use placement, clock trees, global routing, estimated RC and repaired hold timing. The initial large lumped loads pass isolated screens but fail 36 of 66 first-order distributed wiring estimates. Smaller loads initially break fast-corner hold on the fold and serializer. Extra delay repair restores positive slack. The main calculation uses bridge 45 fF, engine 10 fF and fold and serializer 30 fF. All 66 local wiring estimates fit. Routing the assembly could change those margins.
- [113 functional runs](replay/README.md) exercised mapped, routed and repaired variants. Two raw serializer VCDs lost 64 of 34,560 gated flip-flop rises from zero-duration pulses. Direct event monitors saw them. Separate 1 ps perturbations of flop outputs or enable inputs recovered them and increased serializer power by **0.049 µW** at TT. The [diagnostic differences](pulse.csv) are retained separately. The main result uses the original VCDs.
- [All 294 power rows](power.csv) use the matching netlist, load and timing screen. The power table labels total, internal, switching, leakage and clock contributions in mW. Clock power is a subset of total. The report itself states watts even though library leakage is in pW. Counting output transitions directly in the VCD and applying ½ × transitions × ΔC × V² / time agrees with [21 independent load differences](load_check.csv) within 0.87 nW. This checks units and annotation. Glitches, true coupling and analog power need other evidence.

## Reproduce

Run `sh verify.sh` for the archived evidence or `python3 -B cluster.py` for the 312 player cases. `python3 -B chart.py` uses Matplotlib. The full circuit path used Python 3.12, NumPy 2.2.6, Yosys c12172f, Icarus 13 and OpenROAD dcf3613. Use an external scratch directory without spaces for generated designs. No process views belong in the repository.

1. Set `ASAP` to an empty external scratch path and `OR_BIN` to the OpenROAD executable. Export both variables. Run `sh build.sh` here. [Setup](setup.py) verifies the 28 pinned input blobs against [the manifest](manifest.json). The script maps, splits, places and screens each design.
2. Export `ROUTES` as the printed build directory. Run `sh replay/all.sh`. Export `WAVES` as its printed scratch directory.
3. From this directory run `src="$PWD"` followed by `(cd "$WAVES" && sh "$src/meter_all.sh")`. This regenerates activity-based power tables, pulse controls and the load check. Then run `python3 -B cluster.py` and `sh verify.sh`.
