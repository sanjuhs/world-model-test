# Hosted simulation receipts

All **19 Ubuntu jobs** across six GitHub Actions runs completed on 28 December 2026 UTC. The jobs executed the simulations and checks successfully. Several intentionally stressed designs failed electrical limits, as recorded below.

| Run and workflow | Source snapshot | Execution | Results |
|---|---|---|---|
| [52373784720](https://github.com/sanjuhs/world-model-test/actions/runs/52373784720) · [Array](array.yml) | [74f7d9b](https://github.com/sanjuhs/world-model-test/commit/74f7d9bb22eb8952fd35445f5fca0093f1019048) | 14 parallel shards, 7 min 9 s elapsed | 27 explicit 32-wire cases, 18 analog guards passed. [Merged results](../analog/array.csv) |
| [52374242705](https://github.com/sanjuhs/world-model-test/actions/runs/52374242705) · [Replay](replay.yml) | [5bb3721](https://github.com/sanjuhs/world-model-test/commit/5bb3721ed57e31530e2531233912907d59109c45) | 1 job, 23 s | 60 ROM switch cases, 30 passed. Five framing runs and ten streaming tests passed. [ROM results](replay/headers.csv) · [Framing](replay/frame.log) · [Streaming](replay/stream.log) |
| [52375000643](https://github.com/sanjuhs/world-model-test/actions/runs/52375000643) · [Guard](guard.yml) | [c7270a9](https://github.com/sanjuhs/world-model-test/commit/c7270a96ef93720a6531a693094b649b8e7117ba) | 1 job, 3 min 38 s | 46 of 64 supply cases passed. The parity test accepted three and rejected three fault scenarios as expected. [Supply results](guard/power_delivery.csv) · [Parity](guard/parity.log) · [Streaming](guard/stream.log) |
| [52375734105](https://github.com/sanjuhs/world-model-test/actions/runs/52375734105) · [Four-phase taps and three-way replay](stripe.yml) | [d9f289f](https://github.com/sanjuhs/world-model-test/commit/d9f289f6bdb41203dc74fe508363624581168b20) | 1 job, 1 min 17 s | 19 of 100 tap settings met the 20 ps limit. All nine three-way payload and phase combinations plus the abort test passed. [Tap results](stripe/results.csv) · [Best settings](stripe/taps.log) · [Streaming](stripe/stream.log) |
| [52376561910](https://github.com/sanjuhs/world-model-test/actions/runs/52376561910) · [Concurrent reads](joint.yml) | [dd2bad2](https://github.com/sanjuhs/world-model-test/commit/dd2bad2e22a42185f301c1ba7571442d3b9ae615) | 1 job, 3 min 59 s | 43/72 [overlaps](joint/results.csv) and 3/22 [shared stresses](joint/stress.csv) passed. Five [switch sizes](joint/width.csv) and [six tests](joint/test.log) checked. Five [system and routing table hashes](joint/digests.log) matched the original local outputs. |
| [52379277150](https://github.com/sanjuhs/world-model-test/actions/runs/52379277150) · [Review and replay](audit.yml) | [683dc07](https://github.com/sanjuhs/world-model-test/commit/683dc0790f66a20c12c46728d6e1c2f3453ba9f2) | 1 job, 33 s | [16 tests](audit/model.log), [10 revised bridge checks](audit/replay.log) and [15 reset trials plus 3 normal starts](audit/reset.log). Three deliberately early starts lost words. |

[Job receipts](receipts.csv) give the exact source commits, job and artifact IDs, UTC timestamps, byte counts and SHA-256 digest for each original ZIP. The six workflow files here matched their corresponding files under `.github/workflows` at those commits byte for byte. Every downloaded ZIP matched its GitHub artifact digest. The workflow snapshots are archived here for inspection and do not run from this directory.

The [tool summary](replay/versions.txt) covers ngspice 42, Icarus Verilog 12.0 and Python 3.12.3 on Ubuntu 24.04. The array jobs also reported NumPy 1.26.4. The [array study](../analog/README.md) keeps one combined table for all 14 shards. The guard job repeated the ROM header and capacity simulations and framing checks. Its corresponding files exactly matched the replay originals, retained once under [replay](replay/). The [1,080-row capacity table](replay/capacity.csv.gz) is gzip-compressed. The [supply log](guard/supply.log), [ROM header log](replay/header.log) and [capacity log](replay/capacity.log) give selected rows.

## Local comparison

The [offline check](verify.py) matches netlist SHA-256 values before comparing the available transistor replays. For the derived capacity scenarios it checks the model dimensions, grouping, wake schedule and decision flags. Absolute differences below compare local and hosted simulation output. They do not measure silicon accuracy.

| Matched results | Largest observed absolute differences |
|---|---|
| Two reference array decks | 0.001912 fJ/bit at TT and 0.000211 fJ/bit at SS |
| 60 island switch netlists | 0.007862 ns in 95% wake time and 0.09231 mV in minimum read voltage |
| 64 supply network netlists | 0.003490 percentage points of droop and 0.08437 mV in maximum rail voltage |
| 1,080 capacity calculations | 0.108 µW in total modeled ROM power |
| 100 delay-line netlists | 0.01695 ps in worst phase error and 0.002877 µW in power |

All switch, supply and tap pass flags matched. The 94 combined read and wake screens agreed on all pass flags within 0.00322 mV of local rail margin. The three superseded system tables are preserved as gzip files in [baseline](joint/baseline/). The sixth run exercised the corrected schedules and [finite-response model](../challenge.py). All nine [table digests](audit/digests.log) matched local results. The later [continuous-service study](../continuous.csv) with attention and utilization stress ran locally. The two array comparisons use original nominal decks with the same hashing inputs. Additional local handoff trials use different waveforms and capture times. Those trials are documented [alongside the array results](../analog/README.md).

## Verify and reproduce

From this directory, run `python3 verify.py` with the Python standard library. It checks the [retained file digests](retained.sha256), receipt inventory, pass counts, key decisions and numerical tolerances without network access. The retained digests cover data and workflow snapshots, while the receipt hashes cover the original ZIP bytes.

If original artifacts are still accessible, `python3 verify.py --download` uses an authenticated GitHub CLI session to fetch and verify each ZIP again. The workflows request three days of artifact retention. For previously downloaded archives use `python3 verify.py --zips DIRECTORY` with files named after the artifact column plus `.zip`. The checker reads ZIPs in memory, checks every original digest and compares retained tables and logs to the archive contents.

To repeat the computations without Actions, use a disposable checkout at the corresponding source snapshot. Install ngspice, Python 3 with NumPy, curl and Icarus Verilog. From `hardware world model new app/reader-cloud`, run the commands under the simulator step of the linked workflow. Replace the runner-specific model-cache path with a writable temporary directory. For the full array use `python3 -B analog/array32.py --workers 2 --out runs` without a shard argument. For local regeneration at the current revision, follow the [array](../analog/README.md), [phase](../phase/README.md), [frame integrity](../digital/check/README.md) and [streaming](../stream/README.md) instructions. Later revisions include extra checks, so a current rerun can produce more log lines than an earlier receipt.
