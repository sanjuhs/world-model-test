# Fixed framing and a gated bridge under realistic fanout

[Study overview](../../README.md) · [System estimates](updated.csv) · [Cost model](price_handoff.py) · [Timing](timing.csv) · [Power](power.csv) · [Clock edges](activity.csv) · [Unit tests](test_handoff.py)

**The bridge saves 203 mW at 72 groups on random traffic. The more heavily loaded receiver and new framing add 91 mW.** Including the mask bytes, projected input falls from 5.989 to **5.877 W** for dense 8B at 152.56 tokens/s. The gain comes mainly from reducing clock activity during idle intervals. The result still misses 1 W by a wide margin. This is an architecture estimate assembled from independent simulations.

## Single-sequence comparisons

Each estimate includes the [scheduled ring, loaded local reduction and waiting memory](../README.md). The same 4,096 synthetic replies start with a 2,048-token prefix and use a 100M drafter with assumed 85% conditional acceptance. Each range spans correlated and random traffic. The nominal circuit uses typical 55 nm values, a 100 fF RX load and the full-width arithmetic. Columns with 55 nm substitutions still assume KV, attention, draft, static and supply costs. A complete disc, player, SRAM layout, trained inference and supply have yet to be measured.

| Dense model | Groups | Mean tokens/s | Aggressive goals | 55 nm reader and ROM only | Also 55 nm arithmetic and bridge | Also grant clock stops |
|---|---:|---:|---:|---:|---:|---:|
| 8B | 48 | 107.95 | 0.996 W | 1.425–1.457 W | 4.039–4.133 W | 3.800–3.894 W |
| 8B | 56 | 123.38 | 1.119 W | 1.614–1.650 W | 4.619–4.727 W | 4.330–4.438 W |
| 8B | 64 | 138.24 | 1.244 W | 1.803–1.843 W | 5.189–5.309 W | 4.847–4.968 W |
| 8B | 72 | 152.56 | 1.365 W | 1.987–2.031 W | 5.744–5.877 W | 5.348–5.481 W |
| 8B | 84 | 172.75 | 1.539 W | 2.252–2.303 W | 6.550–6.701 W | 6.069–6.220 W |
| 14B | 96 | 114.92 | 1.760 W | 2.597–2.656 W | 7.586–7.763 W | 7.056–7.232 W |

Rates refer to the substituted system. Design goals retain the previous optimistic local price of 0.20 pJ/MAC and 1.6 mW/group including clock and replicas. They also retain the unverified 0.070 pJ/stored bit and 0.080 pJ/raw bit, paying for the additional mask storage. At 48 groups those assumptions yield **0.99584 W**, within 4.16 mW of the limit. The reader substitution replaces the ROM and reader prices with a small 55 nm macro event and the reader circuit results. The next column also substitutes the processed local stages. The last grants clean clock stops for the bridge, arithmetic and output stages in previously identified gaps and during filling, assuming the engines are dedicated. If attention reuses the engines, leaving their clocks running through non-fill gaps gives 5.598–5.731 W at 72 groups. All optional stops retain leakage. Restart and isolation could add power.

## First fix the transfer time

The [previous escape scheme](../path/README.md) can miss a release date despite sufficient gross bandwidth. The [new fixed frame](../fixed/README.md) chooses an 8-bit mask when the ROM is built. Every frame has at least one legal choice. It sends the mask with its complement in the start comma, 136 payload words and one parity trailer. This costs one extra stored byte per 4,096 weights, approximately 1.963 MB per padded 8B image at 48 or 72 groups. Only storage and capacity are repriced. Header distribution and a physical sideband for fetching the extra byte remain open.

The [loaded receiver](../phy/drive/README.md) checks the header, unmasks the payload and checks the trailer. The [gate replay across the full arithmetic slice](../splice/README.md) also exercises the new bridge. Every layer of verification has a different scope. The protocol still accepts some double errors and reordered words. The reader supplies speculative words before the integrity result. Downstream control must discard uncommitted results. The 150-token/s goal needs sustained service for every projection and all groups, beyond the single-slice replay.

## Where the savings came from

The old [500 MHz to 166.7 MHz bridge](../../bridge-eco/README.md) cost 5.530 mW quiet. The [transformation](map.py) enables the receive register only with valid data, gates three holding registers on their existing write strobes, and enables each output register only on a new arrival. The enabled data count is 128 + 384 + 384 = 896 of 949 flops. Control and phase tracking continue to run. The design splits each gate into leaves with the tested sink limit. Each layout uses identical cells and constraints across the three PVT screens, with different output loads for the drive experiment.

| Build | Load per data output | TT quiet / back-to-back random mW | Worst setup / hold ps |
|---|---:|---:|---:|
| Only the fast domain, 16 sinks | 5 fF | 1.597 / 6.591 | 139.5 / 43.2 |
| Both domains, 16 sinks | 5 fF | 0.673 / 6.673 | 48.5 / 25.3 |
| Both domains, 24 sinks | 5 fF | 0.578 / 6.499 | 21.7 / 22.4 |
| Buffered, 16 sinks | 100 fF | 0.683 / 9.269 | 50.8 / 25.3 |
| Buffered, 24 sinks | 100 fF | 0.551 / 9.065 | 21.5 / 1.5 |

This table compares the same earlier reader traffic, without parity. The new **fixed-frame energy** comes from [paced activity](bench.sv) with the masked, checked data. At 196 slow clocks per trio the 16-sink buffered bridge draws **6.690 mW random** and **6.328 mW correlated**. The 24-sink variant's 1.5 ps minimum hold margin makes it a poor candidate for physical variation. All power estimates use edge activity from zero-delay gate replay with estimated global-route RC. For power only, a virtual reference allows clock pins to follow their recorded activity. The separate propagated-clock timing checks retain their constraints. The fixed replay counts exactly 626,688 gated sink rising edges per 1,632 decoded 128-bit words, independent of gaps. In quiet replay the gated registers see zero rises. Ten unannotated RC drivers in the selected layout are unused clock-balancing loads.

## End-to-end timing screens

- The [tap16 pin estimates](sinks.csv) need up to 39.65 fF for three receiving inputs, and up to 94.80 fF for nine abort inputs, before wire. The bridge itself presents up to 23.88 fF on an RX output. The [5 fF bridge](windows.csv) fails at 50 fF with the 920 ps latest input, by 79 ps at the slow corner. Adding 391 core output buffers before placement and timing repair permits the 100 fF data and 200 fF abort loads used in the calculation. The assigned loads include downstream pins. No second wire energy is added.
- The [receiver](../phy/drive/ports.csv) with 100 fF delivers all bridge signals between 256 and 913 ps. The [bridge input screen](chain.csv) uses 200 ps earliest, 1,050 ps latest and 25–250 ps slew. Worst setup and hold are +50.8 and +15.9 ps. Moving the latest arrival to 1,200 ps fails by 19.6 ps. The stage has no 7 ps hard limit from the earlier preferred 920 ps target.
- Loaded outputs arrive 268–1,348 ps from the slow rising edge with 59–409 ps slew. A [receiving engine](../../stream/clocked/README.md) screened at 100–1,500 ps and 25–500 ps slew passes with **1.22 ps worst hold**. These are separate tests. Jointly routed clocks, actual detours, coupling and simultaneous switching can invalidate the result. The analog wire and phase assumptions remain unchanged.
- For a reply of duration T, pay the measured active price for the duration of weight service (passes × trios × 196 × 6 ns). Pay the quiet rate for remaining enabled time and leakage on disabled clocks. In [the substitution](price_handoff.py), remove both previous digital framing and integrity costs before adding the fixed TX and loaded RX. Remove the earlier retimed bridge once. The analog reader, phase budget and trained-model acceptance assumption remain unchanged. The 50 fF alternatives test shorter connections.

## Narrow arithmetic requires a compatibility check

A [36-bit local fold](../narrow/README.md) reduces the incremental arithmetic of that particular stage by 34–35%. A [sample of public trained weights](../samples/README.md) found exceptions to its range. The main table therefore retains unrestricted 60-bit local and 65-bit ring operands. In the optional narrow sensitivity rows, all groups must share one exponent base per output row. Five bits of repeated base storage per 512 weights are charged. The wider packer and ring prices are retained. Transport, final rescaling, fallback hardware and possible accuracy loss have no demonstrated budget. These columns cannot support a whole-model claim.

## Reproduce

Run `sh verify.sh` for 24 RTL scenarios and the numerical checks without external libraries. Run `python3 -B price_handoff.py` to regenerate the 174 scenarios. For the physical runs set `PDK` and `OR_BIN` as for the [earlier reduction](../fold/README.md), and set `ENGINE` to the external `deep16/repaired/fix/output` built by [the gated stream script](../../stream/clocked/run.sh). Run `sh run.sh`. Use the printed scratch directory for `python3 -B collect.py "$SCRATCH"`. The shell script compares nine bridge builds, tests the previous reader, replays three fixed-frame choices and tests the loaded links. Power uses TT at 1.20 V and 25 °C. Timing also checks SS at 1.08 V and 125 °C and FF at 1.32 V and −40 °C.
