# Reading ROM while the next banks wake

[Power gating](../rom/README.md) · [72 supply cases](results.csv) · [First-wake traces](trace.csv) · [22 four-group stress cases](stress.csv) · [Isolated header costs](width.csv)

**The active bank can fall below 1.14 V even when the shared supply stays above 1.18 V.** With one group reading at 64 Gbit/s, the default loop and two stacked 512-device headers give 1.1361 V during a staggered wake. Widening both headers to 640 devices raises the minimum to 1.1453 V. Two groups sharing that supply and waking in lockstep fall to 1.1335 V.

![Simulated rail and active bank voltages relative to the floor, and four-group margins by header width](margin.png)

## Load and timing

[The ngspice deck generator](overlap.py) instantiates two series 55 nm PMOS switches per bank at typical process and 85 °C. Each stage contains the specified number of parallel 720 nm × 60 nm devices. A group has four enabled 16 KiB banks and four sleeping replacements. Banks 0–1 each read 64 bits at 4 ns, banks 2–3 at 6 ns, then each pair repeats every 4 ns. That exceeds the [2.3249 ns minimum cycle at nominal voltage](../../reader-prototype/rom/corners.csv). Framing and idle gaps are absent. The first set is already powered at the DC operating point.

- A default read pulse has 40 ps rising and falling edges plus 960 ps at 6.888 mA. It draws 6.888 pC, equivalent to the [reference 8.2656 pJ internal read](../../reader-prototype/rom/README.md) at 1.2 V. The current tapers below 0.6 V. Pulse shape is assumed. Shorter pulses at the same charge raise peak demand.
- The replacements start waking at 12, 16, 20 and 24 ns. Their gates ramp low over 200 ps. Reads move to the replacement set at 32 ns without a gap. The prior set stays powered in standby through 48 ns. This exercises a boundary, compressing the time between wakes relative to a full 8,192 ns traversal. The default run has 40 reads per group. `pre_ns=40` adds 40 reads before the first wake.
- Each bank has an assumed 10 pF virtual supply. Enabled and standby leakage use the reference 15.4764 and 9.016056 µW at 1.2 V with the [earlier illustrative exponential voltage dependence](../rom/pdn.py). The default shared path has 50 mΩ and 0.65 nH, with 2 nF behind 15 mΩ and 20 pH. The lower impedance case has 20 mΩ and 0.15 nH, with 10 nF behind 8 mΩ and 5 pH. Both add 20 pF directly on the common rail. These are hypotheses for local supply networks. A 10 nF capacitor with only 5 pH effective inductance would need physical justification.
- The common supply and all initially powered banks must stay within 1.14–1.26 V. The same condition applies to every replacement from 4 ns after its own wake. `worst_margin_mV` is the nearest signed margin to either limit. This screen is a design assumption. The library timing at 1.2 V cannot certify read correctness at the selected floor.

## A supply sized for one group may fail with four

The table uses 640 devices per stage, a 1.2 V source and nominal read charge. Each group continues its full read train in phase with the others. With interleaving, only the wake starts move by 1 ns per group. Four groups explicitly simulate 32 islands including 16 replacements on one supply.

| Sharing | Default margin, mV | Lower impedance margin, mV |
|---|---:|---:|
| One group | +5.32 | +15.07 |
| Two groups waking together | −6.52 | +13.29 |
| Two groups interleaved | +3.24 | +14.29 |
| Four groups waking together | −25.42 | +7.10 |
| Four groups interleaved | −4.65 | +12.46 |

For a single group on the default loop, turning on all four replacements at once gives **−25.97 mV**. With 4 ns stagger, changing the phase relative to reads by 0.75 ns leaves only +0.42 mV. A 1 ns delay leaves +11.65 mV including startup. At zero phase, increasing read charge by 20% drops the margin to −3.49 mV. Dropping the source by 1% independently gives −6.84 mV.

[The four-group stress run](stress.py) combines the lower 1.188 V source, 20% more read charge and 40 ns extra warmup. On the lower impedance loop with interleaved waking, 768 devices per stage miss by 1.10 mV. **896 devices pass by 5.32 mV**, but shortening the effective pulse from 1.00 to 0.75 ns loses the margin and fails by 7.92 mV. Even 1,024 devices miss by 9.11 mV on the default loop at 1 ns. Halving the maximum solver step from 8 ps to 4 ps in eight selected pairs changes worst margin by less than 0.03 mV and leaves all eight decisions unchanged.

Wider switches cost area and leakage. The separate [isolated simulation](../rom/header.py) uses a nominal 1.2 V source, standby resistor and a full switch cycle. Moving from 640 to 896 devices per stage raises total channel width from 921.6 to 1,290.24 µm, sleep draw from 81.8 to 114.4 nW per island, wake energy from 16.41 to 17.22 pJ and peak wake current from 64.9 to 87.8 mA. Those values cannot establish applied gate-driver losses or bank area.

`source_pJ` integrates the supply over the full transient, including wake and residual capacitor energy. `load_pJ_per_read` integrates only modeled current at the virtual rail. Neither is an additional charge on top of a budget that already counts these same events. The reference event supplies the current model. The next bench measurements should capture the macro read waveform, simultaneous supply impedance, gate slew and data-valid timing near minimum voltage.

## Reproduce

The archived local runs used Python 3.12, [NumPy and Matplotlib](../../experiments/requirements.txt), curl and ngspice 47. The runner also accepts ngspice 42 for cloud replay. Use the same solver version when comparing exact numerical values. The [model loader](../../reader-prototype/analog/analog.py) checks the pinned files outside the repository. The model's negative Dvt0 warning is retained. The tests use saved results and can run offline.

```sh
python3 -B overlap.py --workers 3
python3 -B stress.py --workers 3
python3 -B -m unittest test_overlap -v
python3 -B plot.py
```
