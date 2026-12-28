"""Count actual clock rises in the gate traces, excluding VCD initialization."""
from pathlib import Path
import re
import sys

for pattern in ("random", "quantized"):
    for used in (425,640):
        raw = Path(f"{pattern}_{used}.raw").read_bytes()
        header, trace = raw.split(b"\n#50400\n", 1)
        trace = b"\n" + trace[:trace.index(b"\n#5170")] + b"\n"
        counts = {}
        for key,name in re.findall(rb'\$var wire 1 (\S+) (tx_word|tx_fast|rx_fast|ECK) \$end', header):
            rises = trace.count(b"\n1"+key+b"\n")
            counts.setdefault(name.decode(), []).append(rises)
        assert counts.pop("tx_fast") == [2560] and counts.pop("rx_fast") == [2560]
        assert counts.pop("tx_word") == [640]
        gates = counts.get("ECK", [])
        assert gates == [used] * (5 * int(sys.argv[1])), (pattern, used, gates)
        print(f"CLOCK traffic={pattern} used={used} tx_fast=2560 rx_fast=2560 tx_word=640 ECK={gates}")
