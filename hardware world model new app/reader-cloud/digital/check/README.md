# Optional frame integrity check

[Quarter-rate reader](../README.md) · [Checker power and timing](results.csv) · [Fault log](logs/gate.log) · [RTL](guard.v)

A single undetected payload flip can change a weight even when the receiver is perfectly synchronized. This experiment adds one precomputed trailer per frame. Its bit at each position is the XOR of that position across the 136 decoded payload beats. RX XORs all 137 decoded beats, including the trailer, and commits only when the 128-bit remainder is zero. A registered decision follows the trailer. No operation should become irreversible until that decision.

The [test](test.sh) changes only the two terminal counts in a scratch copy of the original framing RTL. TX sends one comma, 136 payloads and one parity trailer. Payload and trailer use the same escape rules. Nominal efficiency is 136/138, or 63.072 Gb/s of payload at 64 Gb/s raw. In the worst case every body and trailer beat needs an escape, giving 136/275. A precomputed trailer adds about 0.735% to stored body bits, excluding alignment and physical memory overhead.

| Injection | RTL and gate result |
|---|---|
| Clean frame | Commit |
| One bit in payload | Reject |
| One bit in trailer | Reject |
| Same bit flipped in two payload beats | **Commit despite corruption** |
| Different bits in two payload beats | Reject |
| Trailer equal to reserved escape tag | Escape, recover and commit |

Each scenario delivers exactly 136 speculative payloads to the consumer. Both the [RTL log](logs/rtl.log) and [gate log](logs/gate.log) record cumulative decisions. The fifth and sixth cases also test that the previous decision does not contaminate the next frame. This simple parity detects an odd number of bit changes in any column. It misses even changes in every column, reordered beats and some structured faults. A missing frame or hanging partial transfer also needs an external progress check. No authenticated integrity or general error correction is implied.

## Additional hardware cost

The checker occupies 1,808 µm² of standard cells after global routing and slow-corner repair. It uses a 128-bit rolling register, a counter and a registered decision stage. At 500 MHz the standalone timing margins are +566/+131 ps setup/hold at 1.2 V typical and +65/+26 ps at 1.08 V slow. [Interface assumptions](guard.sdc) include arrival 300–700 ps after the source clock and 5 fF output loads. This is a separately constrained block.

For an [interface sensitivity test](handoff.tcl), the original RX output arrivals were rounded outward to 319–437 ps typical and 563–757 ps slow. At these limits the [typical setup slack](logs/handoff_tt.log) is +829 ps, while [slow setup slack](logs/handoff_ss.log) falls to **+7.8 ps**. Another 25 ps of maximum interconnect delay gives −17.2 ps on the path from rx_error to payload_valid. The optional checker needs a jointly placed and timed consumer interface before claiming system timing closure. This test reuses the original RX launch envelope as a proxy for the 137-beat framing variant.

| Typical checker only | Random | Correlated |
|---|---:|---:|
| Continuous, 63.072 Gb/s | 2.033 mW | 1.952 mW |
| Target, 21.25 Gb/s | 1.539 mW | 1.512 mW |

The estimates include only the new checking logic. The modified framing RTL provides functional stimuli through an ideal parallel loopback. No rerouted serializer, extra line traffic, parity storage, retry hardware or deferred-commit storage is included in these rows. The [testbench](tb.sv) uses its own synthetic random and narrow signed weight distributions with fixed scales. Both include five frames per recorded window and the same scale fraction as the base experiment. The continuous trace uses 690 cycles. The target trace fills to 2,048 cycles with idle. Clock power remains active.

Run `sh rtl.sh` for just the functional test or `python3 -B report.py` to verify the saved reports. With the [base dependencies](../README.md) and READER_PDK set, run `sh run.sh` here for the complete checker-only synthesis, gate simulation and power run.
