# Eight-lane reader RTL

[reader.v](reader.v) contains the two synchronous endpoints. The 64-bit source models the output of external memory. The sink must be able to consume every valid word. [tb.sv](tb.sv) connects the endpoints with fixed delays and checks only public ports. It can therefore also exercise a functional gate netlist with the same ports.

## Timing contract

* Drive the input on the `clk` side and hold it until a rising edge with `in_valid && in_ready`. The first rising edge after synchronous active-low reset starts slot 0. Every slot lasts ten clocks.
* Phase 0 sends eight zeros and takes the input if valid. Phase 1 sends eight ones for an occupied slot. Phases 2 through 9 send bits 0 through 7 of each byte. Lane 0 carries the low byte. For example, input `debce686bd172e7c` produces `00 ff 0c b6 ff cb cd 6b a1 f8` in transmission order.
* During an empty slot the transmitter holds all lanes low for ten clocks. The clock keeps running. The receiver distinguishes active and idle slots by their two header symbols. A nonzero first symbol or mixed second symbol pulses `frame_error` at phase 1 and suppresses the entire word. A legal active header yields one cycle of `out_valid` at phase 9 in the `rx_clk` domain.
* The forwarded clock is `tx_clk = ~clk`. The testbench returns it after 120 ps and delays the data by 145 ps. A rising receive edge samples 475 ps after a data transition at 1 GHz in the ideal logic simulation. These illustrative delays do not model a physical connector. The testbench assumes coordinated reset and slot alignment at both endpoints. Phase recovery, lane deskew, clock-domain crossing to a host, memory access, pads and analog functions are outside this design.

## Traffic and checks

From this directory run `./test.sh` with Python 3, Icarus Verilog and vvp on the path. It checks Verilog-2005 compatibility and runs ten self-checking simulations with 1,024 slots apiece. [stimulus.py](stimulus.py) packs the archived [eight-lane payloads](../../experiments/data/slice_payloads.csv) into two arrays of 1,024 words. The correlated mode uses the CSV's `quantized` rows. Each handshake advances the array by one word and the index wraps at 1,024.

| Clean traffic | Words in 1,024 slots | Verified payload bits | Payload at 1 GHz |
| --- | ---: | ---: | ---: |
| Full | 1,024 | 65,536 | 6.4 Gb/s |
| Target | 850 | 54,400 | 5.3125 Gb/s |
| Idle | 0 | 0 | 0 Gb/s |

Target mode accumulates 425 credits per slot and spends 512 per occupied slot. This yields exactly 425 occupied slots per 512. The nominal 5 Gb/s weight stream gains 6.25% for metadata. The two header bits per lane are already accounted for in the ten clocks per byte.

Both traces passed all three clean cases. Two additional cases per trace inject one bad header bit at occupied indices 0, 16, 32, … and one bad payload bit at indices 8, 24, 40, … . A seeded generator selects the lane and payload bit. The header faults alternate between positions 0 and 1. Full traffic produced 64 header rejections and 64 payload mismatches per trace. Target traffic produced 54 and 53 respectively. These counts match the injection schedule. The **external scoreboard** catches the bad payloads. The RTL has no checksum or retry logic. Corruption turning a header into another legal header can also escape detection. These tests establish functional behavior only and give no measured bit error rate.

## Capture one waveform

```sh
work=$(mktemp -d)
python3 stimulus.py "$work"
iverilog -g2012 -s tb -o "$work/sim" tb.sv reader.v
vvp "$work/sim" "+hexdir=$work" +mode=correlated +activity=target \
    +slots=512 +faults=0 "+vcd=$work/target.vcd"
```

Defaults are `+mode=random`, `+activity=full`, `+slots=512`, `+hexdir=.`, `+faults=0`, and `+seed=81723`. Use `+faults=1` for injection. Omitting `+vcd` disables the dump. The VCD covers `tb/dut` starting at simulation time 4,250 ps (50 ps after reset release), for exactly 10 ns per slot. The scoreboard assumes zero-delay internal logic, so use a functional cell library for gate simulation. Timing closure requires separate analysis.
