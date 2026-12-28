# One ROM path per data contact

[Complete clock comparison](clocked.md) · [Project overview](../README.md) · [Power by component](fast.csv) · [Changes in assumptions](stress.csv) · [10 tokens/s](single.csv) · [Code](budget_strip.py) · [RTL loopback](loop.csv) · [Checks](verify.sh)

**Shorter ROM wires help, but a separate serializer on every lane is expensive.** The 56-group design at a projected 152.95 tokens/s uses **2.27–2.32 W input** before the clock lines across the cartridge. That includes 55 nm memory, internal data paths, serializer gates, a low-swing removable connection and the mixed-node inference player. The earlier central [collection tree](../integration/README.md) projects 3.59 W on random traffic and fails the required 2 ns stage. The local paths pass individual timing screens. The design has no complete floorplan or extracted system clock, and no physical power or model throughput measurement.

## Tested design

Each 32-wire group now has **32 simultaneous storage paths**. Each path needs just 64 bits every 32 ns. The [serializer](gear/README.md) holds 60 bits and emits four bits per 2 ns cycle. Four phase selections then put the four bits onto one physical contact at 2 Gb/s. Each memory block serves only one data contact. Arithmetic, verification and mutable state stay in the player. A two-proposal speculative pass still consumes all dense weights once, with three positions computed together. Performance uses the [same 4,096 synthetic replies](../cadence/findings.md), 2,048-token prefix and 512 outputs. The quoted rates require uninterrupted service through each burst.

| Model | Groups, period | Data contacts | Mean / p05 tokens/s | Correlated / random W | Random mJ/token | Grid area as % of disc |
|---|---|---:|---:|---:|---:|---:|
| 8B | 48, 196 | 1,536 | 107.93 / 100.45 | 1.755 / 1.788 | 16.57 | 71.1% |
| 8B | 56, 138 | 1,792 | 152.95 / 142.49 | 2.275 / 2.322 | 15.18 | 83.0% |
| 8B | 64, 163 | 2,048 | 154.93 / 144.34 | 2.386 / 2.435 | 15.71 | 94.8% |
| 8B | 72, 163 | 2,304 | 170.51 / 158.90 | 2.559 / 2.611 | 15.31 | 71.1% |
| 14B | 96, 196 | 3,072 | 114.92 / 106.97 | 3.223 / 3.286 | 28.59 | 142.2% |
| 14B | 96, 138 | 3,072 | 140.52 / 130.88 | 3.655 / 3.732 | 26.56 | 142.2% |

The table uses the 10 fF tree with extra load margin. The selected grid drops from 192 sites per stripe to 128 at 72 groups. This explains the decrease in reserved area despite a larger contact count. The area uses whole rectangular rows and columns, assumes 90% memory occupancy of each site and allows the entire 120 mm circle. Fitting tiles, cutting lanes, pads, process margins and routing have not been demonstrated. The 14B geometry already fails the raw area check.

## Keep only two simultaneous reads per group

A first [synchronous replay](stripe_order.py) staggered the reads and added a staging register per stripe. The [offset replay](offset.py) eliminates this extra copy by storing each stripe with 0 to 15 leading blank nibbles. Pair j begins j fast cycles before the common first frame. During official data transmission every lane still presents its correct part of the same 128-bit word, including the complete comma, mask and XOR trailer. All lanes pause at scheduled gaps. Prefix offsets do not repeat at frame or layer boundaries. Reset once between passes. The player ignores the leading zeros.

- Issue each ROM read 15 fast ticks before its take. The time from issue to sampling is 30 ns. Successive takes are at least 32 ns apart on a stripe, leaving at least 2 ns after the previous take before its input can be disturbed. Each pair takes a distinct tick modulo 16 in active time. Translating the issue calendar by a fixed 15 ticks preserves that separation even across gap boundaries.
- Over B active beats, two stripes at each offset j require 2 × sum of ceil((B+j)/16) = 2 × (B+15) 64-bit reads per group. This adds exactly 240 bytes/group per pass including the unused final nibbles. The 56-group case stores pre-expanded markers and reads [4,337,090,688 bytes](offset_plans.csv). The [replays](offset.csv) cover a partial tail, an additional 19-tick pause and a natural 2,048-row page crossing. A partial-frame pause is a local serializer test only. The receiver expects uninterrupted frames.
- [32 serializers and a receiver](group.sv) ran together through a behavioral four-phase link for 20 RTL trials. Eighteen clean trials each recovered 1,632 words and committed all 12 frames, at 0.2, 12.5 and 25 ns simulated source delays. Both injected single-bit flips prevented all commits. The [XOR weaknesses](../reduction/fixed/README.md) remain. The full array loopback tests digital sequencing. Separate ngspice tests cover two short physical data patterns.
- Serially wake one island/ns ahead of each active page set. At 56 groups this needs up to 1,860 ns of lead including the 60 ns initial prefetch. The first activation fill has at least 4,608 ns. Each full page lasts at least 65,536 ns. The reported energy reserves one awake macro per lane plus overlapping standby during this lead. The [prior six-bank supply simulation](../storage-service/rail/README.md) does not verify this 32-bank wake pattern. Replaying the new bank currents and clock demand on a shared supply is still required.

## Power audit

At 56 groups, continuous issue and random data, these contributions include 90% conversion once.

| Source | Input mW |
|---|---:|
| ROM reads and clock pins | 297.2 |
| ROM wake and storage standby | 64.9 |
| [Local collection tree](paths/README.md) including Q load and leakage | 354.0 |
| [55 nm serializer](gear/README.md) including gated storage and clocked idle | 358.5 |
| [Analog link](link/README.md), group strobe, phase and predictive digital RX | 370.0 |
| Arithmetic, player network, activations, attention, draft, KV and common costs | 877.7 |

The 55 nm source replaces the earlier digital TX. [Electrical checks](link/channel.csv) use its launch timing and keep the low-to-high converter out of the signal path. The RX still translates down to the player's digital supply. The largest effective analog input is 1.205 fF on the tested edges. The gearbox drives a 5 fF budget. Its quiet local clocks continue through fill and drain. As in the previous ledger the endpoint clocks stop during draft and attention. Dynamic TX costs are per raw bit above idle, counting even the prefix and unused final nibbles at the measured average rate. The gear power trace is a representative mix of active lanes. It is separate from the offset trace used for collection-tree activity.

The 192-site tree with 10 fF final load has 11.78 ns worst slow Q plus data delay. The [gearbox input screen](gear/inputs.csv) accepts 25 ns after issue at up to 400 ps slew under a data-only 15-cycle constraint. ROM and tree clocks are not routed together. The maximum gearbox pin load leaves about 3.27 fF wire budget. Slow-corner hold slack is just 9.9 ps in the wider screen. The 5 fF take output must stay local. Voltage corners, 55 nm memories, [predictive logic](../predictive/README.md), warm standby, fast KV, the 100M draft and 85% conditional acceptance all retain their separately stated limitations. The analog 32-lane source assumes a shared phase reference and short launch wiring. Extra clock distribution, long-distance aggregation in the player, control routing and deskew are outside this table.

Changing to a 20% longer tree and choosing passing repeaters raises the 56-group random case to 2.379 W. Even granting cleaner clock stops, a smaller 9-bit average KV and a different RX, input is 2.228 W before long clock lines. Replacing only the first two conditional rates with [ShareGPT benchmark inputs](../acceptance/README.md) gives 135.37–142.59 tokens/s and 2.329–2.331 W. No 100M draft has demonstrated these rates here.

## 10 tokens/s with the direct 55 nm player

The [single-position comparison](single.csv) keeps the older 55 nm analog and RX charges and the [direct decoder](../direct/README.md) at 70% attention utilization. It replaces both its 0.30 pJ/bit cartridge allowance and its TX price. The new analog downshifter experiment is specific to a predictive receiver and is excluded. The 10-group, P=163 case still serves all 512 outputs within 100 ms with serial cache and attention. At a 2 mW phase allowance per endpoint the new projection is **0.989–1.007 W** before distributing the source clock. Stopping the gearbox clock outside bursts gives **0.974–0.992 W** if restart is free. A 20% longer path with resized repeaters takes that random case to **1.016 W**. None of these margins establishes operation below 1 W.

## Reproduce

Run `sh verify.sh` here to replay the RTL and check all numeric summaries offline. To regenerate the main tables run `python3 -B stripe_order.py`, `python3 -B offset.py`, `python3 -B loop.py --save` and `python3 -B budget_strip.py`. Rebuilding the device views or electrical traces uses the separate [paths](paths/README.md), [gear](gear/README.md) and [link](link/README.md) instructions. The [integration tests](test_striped.py) reconstruct event counts and component charges independently.
