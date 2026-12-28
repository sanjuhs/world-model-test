# A single 256 × 128 activation bank

[RTL](compact.v) · [Functional tests](test.sv) · [Replay counts](replay.csv) · [Timing sweep](timing.csv) · [External memory loads](load/README.md)

**The first implementation failed hold by 75.1 ps with fast input transitions.** A second repair included the early return condition and raised the hold repair target to 65 ps. Its 21 isolated timing checks pass. The narrowest hold margin is 61.8 ps. Both implementations passed all six replay cases. The arithmetic engines and the SRAM still need a shared layout with this controller.

## Protocol and replay

The external fill path writes up to two 1,536-byte chunks to a single 4 KiB SRAM. Each chunk contains 128 consecutive 96-bit activation vectors, packed in groups of four across three 128-bit words. Each vector serves three verification positions. The scheduler controls the SRAM during fill. It asserts `start` with the descriptor on the final write, then hands control to the reader. The controller drives active-low `ceb` only for an accepted read. The first request follows the start edge. Two priming cycles allow the first synchronous SRAM return to enter the [ring](../controller/ring.v).

For each trio of striped frames the controller reads 96 addresses, advancing only on `issue`. Zero-based trio indices below `switch_at` read words 0–95. Later indices read 96–191. A zero switch or a switch beyond the last index keeps the first chunk throughout. A zero length completes immediately. The one-cycle `done` pulse follows the last issued request. The external controller must still wait for the final return and for all three consumers to drain before starting another fill. During that drain a lagging consumer may use the [selector's previous vector](../../share.v) while `ready` is low. A second outstanding lag or an empty ring read sets sticky fault. The scheduler must reset after a fault.

The [test input](vectors_in.py) uses the original seeded three-position generator. The test loads an independent [synchronous array](../memory.sv), checks every requested address, the completion pulse and all 96 bits on each accepted consumer. It reuses the controller without resetting between jobs. The [8B down projection, group 28 out of 48](../ownership/descriptors.csv) uses 100 trios with a switch at 72. The replay includes 3,238 stalled cycles and 6,400 uneven consumer cycles. All 38,400 vector comparisons passed over 9,600 reads. A separate empty read must fault and remain latched through the next idle cycle. This is a seeded functional test with zero gate delay.

## Physical timing

The [build](build.sh) splits four integrated clock gates into 30 branches with at most 16 sinks each. Both runs use ICsprout55 H7CR, a 196 µm square floorplan, propagated clocks and global-route RC. Cell area grew from 9,537 to 9,701 µm² between the [initial repair](build.sh) and [early-input repair](early.sh). The latter retains a 6 ns period and 50/20 ps setup/hold uncertainty. The 3.9 ns activation arrival constraint uses an 8 fF load. [Independent engine tests](../controller/limits/README.md) cover that arrival deadline. No timing exception was added.

| Short-path stress at 4.10 ns request arrival | Base setup / hold ps | Revised setup / hold ps |
|---|---:|---:|
| Typical, 1.20 V, 25 °C | 1,325 / −27 | 1,359 / 65 |
| Slow, 1.08 V, 125 °C | 842 / −75 | 911 / 81 |
| Fast, 1.32 V, −40 °C | 1,529 / 11 | 1,550 / 62 |

[Each corner](probe.tcl) includes 3.50, 3.93 and 4.10 ns consumer request arrivals with 150 ps slew. The short-path stress uses 14 ps slew at SRAM data inputs, an aggressive 100 ps earliest arrival and 9 fF address and enable loads. Both failures originate at Q bit 69. Moving only the earliest data arrival to 500 ps clears those failures. The heavy stress uses 50 fF control loads and 500 ps input slew with a 3.6 ns latest arrival. Parasitic estimates refresh after each load change.

Address and enable both reserve 1 ns for setup and 246, 452 and 187 ps for hold at typical, slow and fast corners respectively. The [memory study](../controller/limits/README.md) covers enable constraints. Restricting address slew to the same 8–400 ps and clock slew to 50–150 ps gives address hold maxima of 238.45, 427 and 175.5 ps respectively. The screening loads exclude unmodeled fill multiplexing and actual clock insertion differences.

The second repair log has 1,257 pin violations against a separate 180 ps slew optimization target, including paths driven by the 500 ps input stress. The checks in the CSV use the standard library limits. Those checks show zero pin violations. Seven clock balancing outputs lack RC annotation. Maximum observed activation slew was 356 ps on the reported paths. Verification still needs clock-gate pulse checks, detailed extraction, physical SRAM and engine integration, and power integrity.

## Reproduction

Run `sh verify.sh` for the six Icarus RTL checks and `python3 -B sta.py` for saved timing regressions. With the [external digital tools](../../../../reader-prototype/digital/README.md), export absolute `PDK` and `OR_BIN` paths and run `sh physical.sh`. This builds both layouts outside the repository, reruns the same replay with each gate netlist, and updates only [timing.csv](timing.csv). The printed build tree keeps the layouts in `repaired` and `repaired/early` for follow-up tests. To test a saved netlist separately use `GATES="$SCREEN/gates.v" sh verify.sh`. The check uses Python 3.12, Icarus 13, Yosys c12172f and OpenROAD dcf3613.
