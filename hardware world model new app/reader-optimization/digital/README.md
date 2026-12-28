[Optimization study](../README.md) · [Power and timing CSV](results.csv) · [Timing reports and test logs](logs/)

# Sharing a forwarded clock across 16, 32 or 64 lanes

**The 32-lane design uses the least digital energy per payload bit in this trial.** Its 1.2 V typical-corner estimate is 0.585 pJ/bit on random bytes and 0.567 pJ/bit on correlated bytes. Timing margin is small. All three designs miss the 1 GHz constraint at the slow corner. These are pre-silicon estimates for the two digital endpoints together.

| Data lanes per clock | Nominal payload (Gb/s) | Cell area (µm²) | Typical mW, random / correlated | Typical setup / hold slack (ps) | Slow setup / hold slack (ps) |
|---:|---:|---:|---:|---:|---:|
| 16 | 10.625 | 3,396 | 6.840 / 6.671 | +30.1 / +31.7 | −865.0 / +35.6 |
| 32 | 21.250 | 6,378 | 12.424 / 12.039 | +8.0 / +12.5 | −818.1 / −31.7 |
| 64 | 42.500 | 14,119 | 25.462 / 24.652 | −104.5 / +15.6 | −939.0 / −210.5 |

Typical is 1.2 V, 25 °C. Slow is 1.08 V, 125 °C with slow cells. Changing all three conditions together cannot isolate voltage scaling. Both use the same global routing estimate and functional activity. The CSV reports the sum of slew and capacitance violation counts in `violations`, with separate columns for each. All typical cases pass those electrical limits. A negative timing slack or any electrical violation disqualifies that operating point. Power in those rows describes forced activity at the stated clock.

## What changed

[reader.v](reader.v) indexes a saved transmit word with one shared ten-phase ring instead of shifting each byte every cycle. The receiver writes directly to the selected output bit. The consumer must sample the bus **only on out_valid** because it changes between complete words. [Synthesis](synth.ys) gates the input word and eight receive bit positions with nine integrated clock gates. The single forwarded clock keeps running through idle slots. These changes mean comparing with the earlier eight-lane design mixes clock sharing, register organization, gate insertion and physical layout.

The [testbench](tb.sv) uses exactly 425 occupied slots per 512. A busy slot sends 0, 1, then eight least-significant-bit-first symbols. Empty slots are zero. Replicate the same [eight-byte pattern](../../experiments/data/slice_payloads.csv) across each eight-lane group to match the analog pattern convention. This creates correlation across groups. Short analog sweeps use a different window. Both RTL and gate simulations checked every launch and reconstructed word on both patterns, including 54,400, 108,800 and 217,600 verified payload bits respectively in 5.12 µs. These are deterministic functional tests without back-annotated delays.

## Timing across the interface

The [constraints](../../reader-prototype/digital/reader.sdc) treat launch and capture clocks separately, with data arriving 400–600 ps after the preceding rising capture edge. The following [16](logs/io_16.log), [32](logs/io_32.log) and [64](logs/io_64.log) lane reports vary that latest arrival at the typical corner.

| Lanes | Latest TX data (ps) | Minimum TX clock insertion (ps) | Difference (ps) | Worst RX setup at 600 ps (ps) | At 687 ps (ps) |
|---:|---:|---:|---:|---:|---:|
| 16 | 326.5 | 167.9 | 158.6 | +58.2 | −28.8 |
| 32 | 392.0 | 193.6 | 198.4 | +54.6 | −32.4 |
| 64 | 504.5 | 210.0 | 294.4 | +13.7 | −73.3 |

The difference compares independent path extrema to screen the analog 165 ps skew assumption. The forwarded rising edge is nominally half a cycle after launch. A latest arrival of 687 ps leaves 313 ps of lead into the next edge. Every receiver misses this stricter test. Calibrate clock phase and lane skew and repeat with real pad loads before claiming end-to-end operation.

## Reproduce

From this directory, with Yosys 0.68+post, Icarus 13, Python 3.12 and OpenROAD dcf3613 on PATH, run the following commands. Set OR_BIN to a specific executable if needed. The [PDK fetcher](../../reader-prototype/digital/fetch_pdk.py) verifies the external ICsprout55 views.

```sh
export READER_PDK="$(mktemp -d /tmp/reader-pdk.XXXXXX)"
python3 ../../reader-prototype/digital/fetch_pdk.py "$READER_PDK"
sh run.sh
```

The script runs three single-threaded implementations in parallel. It leaves intermediate netlists, VCDs and databases in the printed scratch directory. Each width uses a separate square floorplan, respectively 95, 128 and 183 µm per side. [Placement and clock synthesis](route.tcl) name all 11 trees explicitly. In a temporary LEF copy [prepare.sh](prepare.sh) marks ECK outputs as signals so this router recognizes their drivers. Pin geometry and Liberty timing are unchanged. [Repair passes](refine.tcl) use estimated global routing. The 64-lane case defers hold repair until global routing and allows temporary setup degradation. The wider two designs receive [extra setup passes](extra.tcl).

Icarus leaves the library's delayed clock-gate inputs undriven. [test.sh](test.sh) supplies a transparent-low latch followed by an AND gate for functional clock-gate simulation only. [Power and timing](power.tcl) use the actual Liberty cells, including the clock gates, and the gate-level VCDs. Every reported activity pin was annotated. The RC reports list 26, 28 and 80 drivers without parasitics, respectively. This is a global routing model with no detailed extraction or signoff. The digital estimate includes clock distribution and small internal loads. The external lines, I/O analog rails, deskew circuitry, level conversion and memory are separate.

Run `python3 test_reports.py` to check the twelve CSV rows against the archived reports without the PDK.
