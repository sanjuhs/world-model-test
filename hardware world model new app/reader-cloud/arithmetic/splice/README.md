# Swapping all nine MAC engines at gate level

[Replay script](joined.py) · [Original engine inventory](../../reduction/splice/netlists.csv) · [First repair](netlists.csv) · [Wider slew repair](wide_netlists.csv) · [Timing](timing.csv) · [Faults](faults.csv)

**Both fused designs reproduced every timing and failure record from the [tap16 reference](../../reduction/splice/README.md).** Each build passed ten clean trials, six trailer-corruption trials and one deliberate stale-data test. At the 196-slot schedule, the serialized path retained a 21-slot wait for all three launch phases.

Only the engine netlist changed. The runner checks the eight other block digests, including the two alternative receivers. Each group instantiates nine identical [fused engines](../tree/README.md), nine unrestricted 65-bit folds and the original controller, bridge, packer and hop. Each engine uses 7,777 cells versus 11,905 previously. The direct path now has 113,621 library instances and the serialized path 113,603. Both include 1,778 integrated clock gates.

The [same integer oracle and fixed-frame harness](../../reduction/splice/replay.py) check every payload, fold, packed scalar and peer addition required by the original tests. Each engine revision produced 2,880 checked scalars at each of the three output stages. The shared CSVs are stored once because both sets of event records matched the reference byte for byte. All six trailer faults aborted before output escaped. In the stale-data case the bench detected corruption at 45,350 ps. That verdict does not provide a hardware detector.

The netlists ran in functional mode with selected boundary delays. The [separate timing sweep](../tree/chain.csv) shows why the distinction matters. The first repair fails at a 1,500 ps RX arrival under 25–500 ps slew. The preferred `wide` build passes that screen but fails at 1,750 ps even though both functional replays pass. This experiment excludes end-to-end physical skew, a fully timed serializer, a measured link and real memories. It makes no additional energy claim.

Run `python3 -B test_joined.py` for offline checks. Run `sh run.sh` for the gate-level experiment with the [same tools and PDK](../tree/README.md). The script rebuilds in external scratch. To reuse netlists, set `BLOCKS` to the absolute reference splice blocks directory and `TREE_FINAL` to the absolute fused `repaired/fix/close/final` directory containing both `gates.v` and `wide/gates.v`. `JOBS` defaults to four. The runner rejects any unexpected digest or event change.
