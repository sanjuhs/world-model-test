# Hardware world model · The model player

**Keep the player. Swap the model.** A 120 mm stationary cartridge holds the frozen weights of one local language model. The player keeps the processor, conversation state and writable memory. A new model should feel as simple to insert as an album.

[![Open silver tabletop player with the model disc being exchanged](renders/tabletop-open-disc-swap.png)](renders/tabletop-open-disc-swap.png)

**[Quarter-rate reader and the one-watt budget](reader-cloud/README.md)** · The cloud study checks the 32-wire link, sleep switches and direct-to-MAC path. [Dense 8B at 150 tokens/s](reader-cloud/design.png) still depends on unverified energy and model targets.

**[Earlier split-supply 55 nm reader and the 150-token/s goal](reader-recheck/README.md)** · At 10 tokens/s, the revised reader projects to 120–129 mW. At 150, the larger design exceeds one watt before ROM and attention. [Compare power and throughput](reader-recheck/study.png).

**[14B at 100–150 tokens/s](reader-14b/README.md)** · Compare a flash cartridge that loads once with a mask-ROM disc that streams weights. See the [28 nm and 7 nm area estimates](reader-14b/area.csv) and [simulated token rates](reader-14b/schedule.csv).

**[Shared clocks, lower voltage and 150+ tokens/s](reader-optimization/README.md)** · The 32-lane reader comes close to one watt including modeled inference at 10 tokens/s. The [faster design](reader-optimization/fast.md) loads weights into reusable player memory once. [Compare the simulations](reader-optimization/comparison.png).

**[55 nm reader prototype and bench plan](reader-prototype/README.md)** · The routed reader and transistor simulations put the 512-lane reader alone at 1.16–1.32 W for two traffic patterns if every eight lanes have their own clock. [See the power breakdown](reader-prototype/power.png) and [hardware cost estimate](reader-prototype/bench.md).

**[Initial system simulations and reproducible experiments](experiments/README.md)** · In the modeled 8B case the storage-only design reaches 10.51 tokens/s. The [eight-lane study](experiments/slice.md) estimates how much of the power budget the removable contact path could consume. Both studies use assumed hardware parameters.

## Design notebook

| Question | Start here |
|---|---|
| Why reuse the same chip across products? | [Product family, component prices and break-even volumes](notes/reuse-and-cost.md) |
| What belongs on each side of the contact array? | [Eject sequence, bank mapping, alternatives and industrial design brief](notes/player.md) |
| Could a disc hold a model and feed it fast enough? | [Area, media comparisons and parallel bandwidth](notes/capacity-and-bandwidth.md) |
| Could the player decode under one watt? | [Energy budget and proposed eight-lane experiment](notes/reader-proposal.md) |

## Gallery

Ten finished concept renders, including the open player above. Select a view for the original PNG. The artwork explores appearance and placement. Counts, scales, printed markings and routing in these images are illustrative.

### Tabletop player

| [Lid closed](renders/tabletop-closed.png) | [Gold contacts, close up](renders/gold-contact-macro.png) |
|---|---|
| [![Closed player](renders/tabletop-closed.png)](renders/tabletop-closed.png) | [![Contact interface cutaway](renders/gold-contact-macro.png)](renders/gold-contact-macro.png) |

| [Exploded assembly · final circular processor board](renders/exploded-circular-processor.png) | [One wedge of the parallel disc](renders/parallel-disc-wedge.png) |
|---|---|
| [![Separated layers of the player](renders/exploded-circular-processor.png)](renders/exploded-circular-processor.png) | [![Wedge cutaway of the tiled disc and underlying reader](renders/parallel-disc-wedge.png)](renders/parallel-disc-wedge.png) |

### Carry the same idea in a pocket

| [White thumbwheel](renders/pocket-white-thumbwheel.png) | [Blue cassette](renders/pocket-blue-cassette.png) | [Phone and model card](renders/phone-model-card.png) |
|---|---|---|
| [![White handheld](renders/pocket-white-thumbwheel.png)](renders/pocket-white-thumbwheel.png) | [![Blue handheld](renders/pocket-blue-cassette.png)](renders/pocket-blue-cassette.png) | [![Phone with removable model card](renders/phone-model-card.png)](renders/phone-model-card.png) |

### Programmable storage alternatives

| [One shared SSD controller](renders/ssd-single-controller.png) | [Four independent paths](renders/ssd-four-independent-paths.png) |
|---|---|
| [![Single-controller cutaway](renders/ssd-single-controller.png)](renders/ssd-single-controller.png) | [![Four separate controller paths](renders/ssd-four-independent-paths.png)](renders/ssd-four-independent-paths.png) |

### Superseded draft

[Early exploded view with a rectangular PCB and reversed hinges](renders/draft/superseded-rectangular-board.png). Retained for design history only. Use the [circular assembly](renders/exploded-circular-processor.png) as the reference.

All eleven files are byte-for-byte copies. Verify the [checksums](renders/SHA256SUMS) from this directory with `(cd renders && shasum -a 256 -c SHA256SUMS)`.
