# Six-bank ROM handoff on a shared 55 nm supply

[Transient results](results.csv) · [Per-bank schedule](events.csv) · [Native samples around the worst margin](trace.csv) · [Storage budget](../README.md)

**Serial wake helped, but the read pulse still sets the limit.** In the four-group low-impedance simulation, the serial wake passed a 1.14–1.26 V screen by 5.35 mV at a 1 ns pulse. Delivering the same read charge in 0.75 ns missed by 8.22 mV. Neither wake policy passed on the standard loop under stress. At nominal 1.2 V and reference read charge, the same standard loop cleared the screen by 5.51 mV with local staggering and 9.89 mV with serial wake.

| Supply and read stress | Local four-group stagger | Serial across 56 groups |
|---|---:|---:|
| Standard loop, 1 ns | −18.30 mV | −12.96 mV |
| Low impedance, 1 ns | +4.59 mV | +5.35 mV |
| Low impedance, 0.75 ns | −9.00 mV | −8.22 mV |

The stressed cases use 1.188 V and 20% extra read charge. Margins include the central rail and all live virtual bank supplies. Timing near the voltage floor is uncharacterized. A positive value means only that the voltage proxy stayed inside the window.

Changing only the standard capacitor from 2 to 10 nF left the serial case **11.18 mV below** the floor. The better result depends on the impedance of the feed and local capacitor connections. Starting all 24 replacement banks simultaneously on the low-impedance network reduced an active bank to 1.0684 V. That is a 71.62 mV deficit. The modeled regulator peak there was 236 mA. It cannot be compared directly with a sum of isolated header peaks because the local capacitors also source charge.

The worst point can precede any local wake. Under standard stress the local stagger dipped to 1.12171 V at −223 ns, five nanoseconds after the skipped line. The no-wake control reproduced that value. The serial schedule had already started waking banks and reached its minimum at read startup. Over just the active wake windows on the low-impedance loop, the serial and local minima were 1.14551 V and 1.14623 V. The windows have different durations. A measured read waveform and package impedance are the next inputs needed to choose reliably between policies.

## What is connected

The [ngspice circuit](rail.py) specializes the [existing four-bank test](../../overlap/README.md) for **four groups with 24 live and 24 replacement banks**. It uses the same two series PMOS switches per island in the ICsprout55 1.2 V SVT community model, typical process at 85 °C. Each switch has 896 parallel devices of 720 nm width and 60 nm length. A 200 ps ideal gate ramp charges a 10 pF virtual bank. Read, enabled and standby loads are behavioral proxies based on the [16 KiB ROM](../../../reader-prototype/rom/README.md). No ROM cells are simulated.

- The standard feed has 50 mΩ and 0.65 nH in series. Its local 2 nF capacitor has 20 pH ESL and 15 mΩ ESR. The cap-only test changes that capacitor to 10 nF. The low-impedance route uses 20 mΩ, 0.15 nH, 10 nF, 5 pH ESL and 8 mΩ ESR. All include an additional ideal 20 pF on the common rail. Achieving 5 pH with a 10 nF local capacitor requires physical evidence.
- Each nominal 8.2656 pJ read at 1.2 V implies 6.888 pC. At +20%, the source pulses draw 8.2656 mA or 11.0208 mA per reading bank. A 40 ps linear ramp on either side preserves the specified integral. All bank integrals are checked. The current tapers below 0.6 V. The ideal gate driver, regulators, processing and interface logic are external.
- The 376 ns window follows the first [dense P=138 boundary](../schedule.py). A read issues two adjacent 64-bit banks in each group every 2 ns, rotating across three pairs, with a 6 ns minimum per bank. Four groups issue in phase. The marker at −228 ns reuses a carried byte. That skipped line leaves 185 pair reads per group, 1,480 macro events in total. The time origin is the **first replacement read**, 10 ns before the corresponding TX beat. The old set reaches standby at the boundary and disconnects at +6 ns. Replacement supplies enter the voltage screen 4 ns after each wake starts, before their first read.
- The serial policy reproduces groups 52–55 of 56. Starts occur at −292 to −289 ns, then repeat every 56 ns for each next bank, ending at −9 ns. Local staggering wakes those groups at 1 ns intervals from −32 through −9 ns. Synchronous wake starts all 24 at −8 ns. The quiet control continues the same reads without switching sets. Only these four groups share the modeled source. Other groups, common upstream wiring and different positions in the serial sequence require separate tests.

## Interpreting the archive

Halving the maximum solver step from 8 to 4 ps changed both stressed 1 ns low-impedance margins by under 0.001 mV. This checks numerical resolution only. Times are relative to the bank change. `overlap_min_V` covers reads from the first wake to just before the change. The quiet control uses the same −32 ns time split as local staggering. `supply_pJ` integrates source power over the finite window. `read_pJ` integrates only the local behavioral loads per read, weighted by instantaneous voltage. Neither is an extra charge to add to the storage budget. The final capacitor states can differ. The archived samples retain the solver points within 95 ps of each case’s limiting instant, keyed by the first twelve digits of its deck hash.

## Reproduce

Run `python3 -B test_rail.py` offline to verify the archive, event sequence and deck hashes. For fresh runs use `sh run.sh --models "$CACHE"` with a writable external cache, Python 3.12, NumPy, curl and ngspice 47. The [loader](../../../reader-prototype/analog/analog.py) verifies the public model hashes. It preserves the negative Dvt0 warning in the results. The sweep runs one low-priority process at a time. Set `--work` to an external scratch path to resume a run from matching deck hashes. Raw vendor inputs never enter this directory.
