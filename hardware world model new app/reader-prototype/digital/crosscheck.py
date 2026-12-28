"""Compare the functional gate VCD buses against the SPICE stimulus, one UI at a time.

This checks frame order, payload bits and idle slots. It does not establish
analog timing closure. Run with the working directory containing gates.sh's VCDs
as the only argument.
"""
import argparse
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analog"))
from analog import scheduled


def check(path, bits):
    header, body = path.read_bytes().split(b"$enddefinitions", 1)
    if not re.search(rb"\$timescale\s+1\s*ps\s+\$end", header):
        raise ValueError("Expected 1 ps VCD timestamps")
    buses = {}
    for bus in (b"tx_data", b"rx_data"):
        code, = re.findall(rb"(?m)^\$var wire 8 (\S+) " + bus + rb" \[7:0\] \$end", header)
        buses[code] = bus.decode()
    events = {code: [] for code in buses}
    pattern = rb"(?m)^(?:#(\d+)|b(\S+) ("
    pattern += b"|".join(map(re.escape, buses)) + rb"))$"
    time = None
    for m in re.finditer(pattern, body):
        timestamp, value, code = m.groups()
        if timestamp:
            time = int(timestamp)
        else:
            events[code].append((time, int(value, 2)))

    # tb.sv starts recording at 4250 ps. The first symbol launches at 4500 ps.
    # Sample 350 ps after each launch, after the ideal 145 ps data delay.
    if time != 4250 + len(bits) * 1000:
        raise ValueError(f"{path.name}: unexpected VCD end time {time}")
    sample = 4850 + 1000 * np.arange(len(bits))
    expected = (bits * (1 << np.arange(8))).sum(axis=1)
    for code, bus in buses.items():
        stamps, vals = np.asarray(events[code]).T
        indices = np.searchsorted(stamps, sample, side="right") - 1
        if indices.min() < 0:
            raise ValueError(f"{bus} undefined at first sample")
        mismatch = np.flatnonzero(vals[indices] != expected)
        if len(mismatch):
            raise ValueError(f"{path.name}: {bus} differs at UI {mismatch[0]}")
    print(f"PASS {path.name}  UI={len(bits)}  occupied={bits[1::10, 0].sum()}  "
          f"raw_bits_per_bus={bits.size}  tx_mismatches=0  rx_mismatches=0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vcd_dir", type=Path)
    args = parser.parse_args()
    for mode in ("target", "full"):
        for vcd_tag, spice_tag in (("random", "random"), ("correlated", "quantized")):
            check(args.vcd_dir / f"{vcd_tag}_{mode}.vcd", scheduled(spice_tag, mode))
