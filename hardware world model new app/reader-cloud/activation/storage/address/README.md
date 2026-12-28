# Issuing finite packed activation reads

[System model](../../price.py) · [Sequencer](address_seq.v) · [Schedule](schedule.csv) · [Joined controller](../controller/group.v)

A group can replay the same input vector across output rows without fetching a new vector from the global source. Each 64-column tile needs 64 activations at three positions, or 192 bytes. The controller reads 12 consecutive 128-bit SRAM words and presents 16 consecutive 96-bit vectors. Three engines share these inputs across 24 output rows.

## Assigning tiles

The existing model fixes the total padded work but leaves address order open. This implementation walks output rows first in blocks of 24, visiting every input column of one row block before moving to the next. For a matrix of R rows and C input columns, define Q = C / 512. All modeled widths are multiples of 512. One chunk covers eight tiles, or 96 reads, and fits entirely within one row block. Each trio of physical frames carries one chunk per group.

For group k of G and zero-based trio t, the CPU assigns global chunk t × G + k. Its first output row is 24 × floor(chunk / Q), and its first local SRAM word is 96 × (chunk mod Q). The number of trios is ceil(ceil(R / 24) × Q / G). A group’s data across chunks must be reduced with the other groups contributing to the same output row. The reducer and matching weight layout are outside the sequencer.

Pad incomplete 24-row blocks with zero weights. If a final global chunk exceeds the valid row blocks, use a full dummy chunk with zero weights and suppress its results. The same legal activation reads still occur and are charged. Validity masks and zero weights are obligations of the model packer and consumer. The SRAM never has to read outside its filled vector. The final head follows the synthetic residual matrix in [price.py](../../price.py), without assuming a real checkpoint vocabulary.

| Per full weight pass | 8B, 48 groups | 14B, 96 groups |
|---|---:|---:|
| Projection launches | 129 | 193 |
| Trios | 13,635 | 11,997 |
| Packed reads per group | 1,308,960 | 1,151,712 |
| Fill writes per group | 160,512 | 263,616 |
| Partially populated 24 × 64 tiles, all groups | 11,328 | 18,128 |
| Entirely dummy tiles, all groups | 23,744 | 88,304 |
| Extra weight slots, all groups | 42,250,240 | 152,237,056 |
| Mean changed address bits per successive read | 2.002 | 2.003 |
| Fraction of successive reads changing SRAM bank | 0.700% | 1.249% |

Each CSV row is one projection before its repeat count. Address transitions compare consecutive accepted 12-bit addresses within a projection across all groups. Stalls hold the address. Launch and refill transitions are excluded. These counters describe logical changes only. They do not measure switch capacitance or supply power.

## Interface

- Pulse `start` for one rising edge when idle. Sample precomputed `first = k mod Q`, `span = Q`, `stride = G mod Q` and `trios` together. Use span 1–28, first and stride strictly below span, and length 0–4095. The external descriptor generator must enforce these bounds. A zero count ends immediately. An active sequence ignores start.
- Launch on the last fill edge when possible. Feed registered `valid_address` and `bank` to groupfeed and registered `addr` to the SRAM word address. Connect groupfeed’s `issue` back to the sequencer. One accepted request per 6 ns is the intended rate. Three 32-word pages make a chunk. At the first page boundary the next chunk index is precomputed with a conditional subtraction. Only the five low address bits count every accepted read. The bank and word address stay fixed until issue.
- Keep consumers inactive for two priming cycles following launch. Launching later than the last fill edge requires charging that additional time. The registered `done` pulse after the final accepted request marks the **end of issue**. The synchronous response, queued words and last lagging consumer may still be outstanding. Wait until all engines finish their expected 128 × trios vector takes before refilling and starting another projection. After faults, synchronously reset the sequencer, groupfeed and consumers together and discard provisional work.

## Checks

Run `python3 -B schedule.py` here with Python 3.10+ and Icarus Verilog. Add `--save` to regenerate the CSV. The [CPU reference](schedule.py) enumerates every group of each distinct projection shape, checks padded row and tile counts and compares repeated read/write totals with [service.csv](../service.csv). Repeated layers and groups with identical descriptors reuse a single RTL replay after checking that the expected address lists match.

- [Standalone RTL](test_address.sv) checked 127 distinct descriptors, 2,775,456 accepted requests and 169,194 explicit hold cycles. It covers back-to-back launches, reset partway through a chunk, zero length, and backpressure at page and chunk edges.
- [Joined RTL](test_chain.sv) exercised the final 11 trios of the last group of each of ten projection shapes. A synchronous SRAM pin model returned tagged data through the packed feeder, ring and shared selector. All 42,240 consumer vectors matched from 10,560 reads with 6,040 stalled request cycles. The ten sessions reused state after draining, including uninterrupted consumption, forced pauses and a lagging engine catching up after the final request.

No new power or physical timing result follows from these functional checks. Registering the address eliminates a combinational issue-to-address path. The sequencer still needs timing analysis with the SRAM address load, issue path, clock tree and the consumer.
