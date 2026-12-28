# How much power margin remains for memory and clocks?

[Study](README.md) · [Simulation](margins.py) · [Paired results](margins.csv) · [Tests](test_margins.py)

**Earlier baseline.** See the [revised results](restart.md) for draft state recovery, complete stripes and clock gating. This page preserves the original two-step draft calculation for comparison.

**The projected 115 tokens/s at 0.891 W needs a substantially lower idle cost than the simulated 55 nm reader.** Reusing just that analog idle draw, the forwarded clock and the lowest phase allowance consumes 4.579 mW per group. Even granting free digital and replica clocks, this raises input to 1.050 W. That makes an idle-power measurement a priority before scaling the connector.

## Where the one-watt budget breaks

For each configuration, the same 4,096 simulated 512-token replies are repriced without changing accepted tokens or adding idle time. Dense 8B W4, two proposals, 85% conditional acceptance with clustered rejections, 2,048 starting context, four issue slots per attention MAC and 70% compute utilization match the [continuous study](sustained.md). The first row uses the same aggressive mixed-node energy objectives. Every row below it replaces selected objectives with independent stress values. The comparisons do not infer 28 nm, 12 nm or 7 nm power from 55 nm.

| Substitution | 48 groups, 115.27 tokens/s | 52 groups, 124.18 tokens/s |
|---|---:|---:|
| All original goals | 0.891 W | 0.950 W |
| 55 nm small ROM event only | 0.992 W | 1.059 W |
| Small ROM plus 20 fJ/bit for distribution | 1.026 W | 1.096 W |
| Analog clocks and idle floor, no replica idle fee | 1.050 W | 1.122 W |
| Same with 0.6 mW/group replica idle | 1.082 W | 1.157 W |
| Random 55 nm front end, 0.6 mW per clock endpoint and small ROM | 1.404 W | 1.505 W |

At 48 groups, replacing the ROM event alone consumes 101 mW of the original 109 mW input margin. The [reference bank](../reader-prototype/rom/corners.csv) at 85 °C spends 8.2656 pJ per 64-bit read, or 0.12915 pJ/bit, before larger distribution networks. Another 0.020 pJ/bit is a sensitivity assumption. Only a 28 nm characterization can confirm the selected storage target.

| One variable changed at a time | 48 groups | 52 groups |
|---|---:|---:|
| ROM maximum for mean power, pJ/stored bit | 0.13379 | 0.09697 |
| ROM maximum for ≥99% of replies to reach 100 tokens/s under 1 W, pJ/stored bit | 0.13364 | 0.09689 |
| Maximum total fixed cost per group including replica idle, mW | 3.645 | 2.460 |
| Maximum incremental link cost, pJ/raw bit | 0.14333 | 0.10678 |

Each boundary holds all other goals fixed. The ceilings are exclusive and cannot be combined. Negative entries in the [sweep](margins.csv) mean the other costs already exceed the budget. An empty joint ceiling means even free ROM would not put 99% of these simulated replies below one watt at the requested rate. The 99% screen describes this synthetic sample, with no statistical guarantee on real workloads.

## Accounting and reproduction

- The experiment records elapsed milliseconds, input millijoules and complete verification passes for each reply. It subtracts the original 0.070 pJ/stored bit, 0.080 pJ/raw bit and 1 mW/group. It adds the substituted terms and applies 90% conversion once. The separate replica allowance stays at 0.6 mW/group except in the inclusive floor case, where it is explicitly credited back. Storage reads 34.25 Gbit per pass for 8B including the stored parity trailer. The wire transmits 34.5 Gbit including the generated comma.
- [Analog idle](analog/idle.csv) adds 2.795 mW/group, [clock forwarding](../reader-recheck/clock/results.csv) 0.585 mW, and two [phase controls](phase/README.md) at least the modeled 1.2 mW combined. The [digital endpoints and checker](idle-eco/idle.csv) add 3.805 mW in full front-end rows. Dynamic power uses the full-minus-idle increment to avoid charging clock power twice. The full front end remains an endpoint interpolation without integrated routing or closed-loop clock recovery.
- The alternate divider column changes conversion efficiency on the 0.30 V reference divider alone from 90% to 60%. Its 0.45 mW/group already appears in the analog idle simulation. At 48 groups the additional input cost is 12 mW. The advanced-node target does not specify that divider, so the column is unchanged there.
- Rebuild with `python3 -B margins.py` and run `python3 -B test_margins.py`. The tests reconstruct each full-duty endpoint, verify the one-watt boundaries using SI units, exercise the two sides of the strict 99% cutoff, compare all saved rows and reproduce the original 48- and 52-group cases.

**Bench decision.** Separate the clocked-zero plateau from the incremental charge per received word. The 48-group design requires less than 3.645 mW per group for all fixed group costs even at the original 0.070 pJ/bit ROM goal. With the reference 0.12915 pJ/bit read cost, only about 1.75 mW/group remains. Test duty-cycling and shared phase generation only with reacquisition, reference settling and their lost service time included.
