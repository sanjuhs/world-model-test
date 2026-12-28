# One complete nine-engine group at gate level

[Gate timing trace](timing.csv) · [Rejection tests](faults.csv) · [Block digests](netlists.csv) · [Rebuild](build.sh) · [Replay](replay.py) · [Reference RTL](../fixed/README.md)

**Both assembled paths delivered all expected values at slot 196 in all three launch phases.** With the behavioral 4-to-1 serializer and the repaired receiver, a fixed 21-cycle wait worked in every phase. The direct loopback required 21, 22 and 21. That one-cycle difference comes from clock alignment. It does not establish a faster physical receiver.

## Blocks and stimulus

Each trial links independently placed and globally routed ICsprout55 netlists. The 32-lane group includes TX73, one of the [two loaded RX builds](../phy/drive/README.md), the [loaded16 bridge](../handoff/build.sh), [split16 activation feeder with history](../../activation/storage/controller/README.md), nine [tap16 MAC engines](../../stream/clocked/README.md), nine [split16 folds](../fold/README.md), one [tree packer](../packer/README.md) and a [65-bit split prefix hop](../hop/README.md). No arithmetic or controller block in that list uses an RTL fallback. The two instances of the design use 150,773 and 150,755 standard cells respectively, each including 2,057 integrated clock gates. [The inventory](netlists.csv) counts library instances in the emitted Verilog, with a separate row for each RX option. Multiply by copies and include only one RX.

The [adapter](adapt.py) reuses the fixed-frame bench and specializes the hop to the synthesized width. Each clean run supplies 12 frames, including the mask byte and XOR trailer, and checks four consecutive trios of 72 results. The [integer reference](../path/run.py) decodes the original unmasked ROM, signed INT4 weights, signed INT8 activations and binary16 scales. It checks the result of each 512-column fold, the serialized 65-bit value and its sum with a known testbench peer. Ten successful runs checked 2,880 values at each of those three stages. The serial variant additionally checks every payload beat and first-word flag after the bridge. The six serial runs checked 9,792 such beats. Synthetic patterns repeat across runs.

## Edge convention and timing

Slot zero is the last slow rising edge **before** the true TX comma. One slot is 6 ns. The hop samples on the indicated slot, then exposes its registered output for downstream sampling one slot later. Each row of [timing.csv](timing.csv) describes a trio in picoseconds. The last timestamp is the downstream sample of scalar 72.

| Path and traffic | TX period, slots | Wait, slots | First hop input, slot |
|---|---:|---:|---:|
| Direct b16 with escape stress, mixed or varying mask | 196 | 21 / 22 / 21 by phase | 196 |
| Direct b16, back-to-back quantized | 138 | 0 | 174 |
| Serialized hf16-102-24, varying mask, three phases | 196 | 21 | 196 |
| Serialized, back-to-back quantized | 138 | 0 | 175 |
| Serialized, escaped weights before offline coding | 196 | 105 | 280 |
| Serialized, random, zero added delays | 196 | 0 | 175 |

The [serializer](../../digital/front.sv) models 32 lanes, each carrying four bits per 2 ns clock. The RX samples a complete word 3.350 ns after TX registration, versus 2 ns in direct loopback. The serial bench shifts both RX clocks by 1.350 ns, maintaining the bridge's fixed phase relationship. In phase 1 this also moves the previous slow edge into the preceding slot. After shifting edges and accounting for dwell, **all nine first and last lane times, parity approval and both ends of the 72-word output bursts reproduced the RTL trace**. The last parity approval preceded first capture by 143–147 ns.

[The serial harness](serial.svh) uses fixed inertial delays at two boundaries to check functional alignment. It sweeps RX output arrivals of 0, 920, 1,050 and 1,100 ps and bridge outputs of 0, 1,500 and 1,750 ps in selected combinations. Three phase runs use 1,050 and 1,500 ps. The [independent RX timing screen](../phy/drive/timing.csv) reports 912.845 ps maximum at 100 fF for the repaired version at the slow corner. The [separate bridge and engine screens](../handoff/chain.csv) show why a digital pass alone is insufficient. Bridge setup is −19.6 ps at a 1,200 ps arrival, and engine setup is −136.8 ps at 2,000 ps. The functional simulation cannot expose those setup failures. Even the passing 1,750 ps engine case has only 1.22 ps of minimum hold slack at the slow corner.

## Rejection and limitations

Six corrupted-trailer runs raised bridge abort before any fold, packed word or hop output escaped the affected trio. The direct cases flip the last trailer in each phase. The serial cases flip each trailer once across the three phases. Abort was seen 15–19 ns after the affected trailer in direct loopback and 16.35–20.35 ns with serialization. The [seventh test](faults.csv) deliberately delayed RX data to 2,100 ps while control arrived at 1,050 ps. The **testbench** caught stale data on lane 0, beat 0. A hardware monitor for this error would require additional logic. The XOR limitations from [fixed framing](../fixed/README.md) remain.

Cell models run in functional mode. There is no delay back-annotation, joint chip layout, measured connector, transistor-level serializer, complete SRAM or ROM timing, off-chip peer, full ring or inference workload. A synchronous array supplies the SRAM response. The tests validate logical connectivity, cycle scheduling and integrity behavior. They do not measure system energy or demonstrate whole-system timing closure.

## Reproduce

Use the [existing ICsprout55 cache setup](../../digital/README.md) with Python 3.12.13, Icarus Verilog 13, Yosys 0.68+post c12172f and OpenROAD dcf3613. Set `PDK` to the absolute cache path and `OR_BIN` to the OpenROAD executable. Run `sh build.sh` here and use its printed `python3 -B replay.py .../blocks` command to replay all 17 trials. It runs four simulations in parallel by default. Select a different count with `--jobs`. The script checks exact block digests before replay and compares CSVs afterward. The `--save` option regenerates the tables if intentionally updating a build. Run `python3 -B test_splice.py` for four independent checks of the archived results without a PDK. Build files stay in the printed temporary directory.
