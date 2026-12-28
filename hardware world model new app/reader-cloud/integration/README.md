# What happens when storage and the interface are included?

[Overview](../README.md) · [Code](balance.py) · [72 replays](balance.csv) · [243 sensitivities](sensitivity.csv) · [Checks](test_balance.py)

**Dense 8B at about 153 tokens/s projects to 1.56–1.60 W before collecting the data from the ROM array.** One centralized 1.2 V wiring example adds 0.71 W at the input on random traffic. None of the component-based cases meets the combined 100 tokens/s and 1 W requirement. The three-position schedule still assumes 85% conditional acceptance of two draft proposals, giving 2.565 emitted tokens per pass. No complete player or trained model was run.

| Model | Groups, period | Mean / p05 tokens/s | Correlated / random before ROM wiring, W | Random plus isolated direct wires, W | Random plus full-swing tree, W |
|---|---|---:|---:|---:|---:|
| 8B | 48, 196 | 107.93 / 100.45 | 1.208 / 1.236 | 1.776 | 2.643 |
| 8B | 56, 138 | 152.95 / 142.49 | 1.557 / 1.597 | 2.306 | 3.590 |
| 8B | 64, 163 | 154.93 / 144.34 | 1.630 / 1.670 | 2.342 | 3.689 |
| 8B | 72, 163 | 170.51 / 158.90 | 1.794 / 1.838 | 2.535 | 4.060 |
| 14B | 96, 196 | 114.92 / 106.97 | 2.179 / 2.231 | 3.181 | 4.869 |
| 14B | 96, 138 | 140.52 / 130.88 | 2.475 / 2.539 | 3.700 | 5.760 |

The last two columns are separate [centralized routing sensitivities](../distribution/README.md). Each uses one transmitter per group. Add either direct wire W or tree W plus tree leakage in W, divided once by 0.90, to the random input estimate. Straight wires assume isolated shortest connections with no collection logic. The X8 tree fails 2 ns timing and its grid exceeds the disc at 72 or more groups. Rates are supplied as load requirements in those cases. At 14B the raw 55 nm macros themselves do not fit one disc.

## How the estimates fit together

For 8B at 56 groups and full issue, the random [cadence case](../cadence/findings.md) gives 1.56523 W. [Explicit ROM service](../storage-service/README.md) replaces internal read energy and the embedded generic retention charge, yielding 1.58172 W. The [mixed voltage interface](../translation/README.md) and updated TX load on the same old test data give 1.60409 W. Replacing that stimulus by an encoded 512-bit window gives **1.59683 W**, or 10.44 mJ per output token. A 150 tokens/s system at 1 W can use only 6.67 mJ per token. A short electrical window is insufficient to establish an activity distribution or bit error rate.

Of the 1.597 W, 878 mW goes to the player including local arithmetic, shared KV access, draft, attention, ring, activations and the common allowance. The macro array takes 335 mW and the link including both digital endpoints, forwarded clock and phase generation takes 384 mW. All three include conversion. At this rate **only 122 mW remains for the entire cartridge, its wiring and the full link** if the rest of the player stays unchanged. Even a free link cannot solve that problem on its own.

The analog estimates integrate up and down conversion, all active supply rails, clocked idle, reference and the 10 fF sampler load. The 5 fF serializer input is charged at the digital TX. Charge the digital endpoint increment per trio and actual burst count, interpolate the 163-cycle case between active replays, then apply leakage during stopped gaps. Prime, fill, drain and dispatch remain clocked. [Independent reconstruction](test_balance.py) checks the two directly characterized cadences using payload bits and per-bit fees, and all 72 rows using supply and digital deltas. A 60% converter on just the modeled low-voltage I/O and reference rails raises the 56-group random result to 1.638 W. Separate strobe efficiency stays at 90%.

## What helps, and what remains unproven

- At 56 groups, granting clean local clock stops, a 9-bit average KV and ungated RX during active periods lowers projected random input to 1.521 W before collection. Independent KV reads at three positions instead of one raise the baseline to 1.757 W. A 2 mW phase allowance per endpoint raises it to 1.771 W.
- The same 56-group schedule falls to 135–143 tokens/s when [published ShareGPT position rates](../acceptance/README.md) replace the assumptions. The published models do not establish those rates for the much cheaper 100M draft proxy. Cache traffic, acceptance, target quality and end-to-end timings all require a real model pair.
- Power combines predictive 7 nm logic, 55 nm circuit models and external assumptions. Temperature and supply corners differ between blocks. The TX converter has less than 0.54 fF connection budget and the slow RX misses the original narrow slew window. The wider digital screen passes. No practical inter-chip attachment is established at those loads. The ROM collector, address tree, aligner, detailed phase recovery, matched memory crossings and product electronics still require a design and calibration.
- Tightening the wire clock, increasing the number of contacts or making the reader faster does not reduce energy per dense pass. A useful prototype must demonstrate energy per correctly accepted token, including repeated target calls, rejected proposals and clocked idle.

Run `python3 -B balance.py` and `python3 -B test_balance.py` here. Inputs are archived numeric tables. The [reader](../translation/run.sh) and [supply network](../storage-service/rail/run.sh) have separate ngspice rebuilds.
