"""Clip the cyclic gate VCD to exactly 640 words. Rescale zero-delay event times."""
from pathlib import Path
import re
import sys

def scale(path, rate):
    raw = path.read_bytes()
    assert b"\n\t1ps\n" in raw
    start, span = 50_000, 5_120_000
    assert b"\n#50000\n" in raw and raw.endswith(b"#5176000\n")
    # The event order is identical at each rate. Rounding is <= 0.5 ps.
    boundary = raw.find(b"\n#5170")
    assert boundary > 0
    def mapped(m):
        return b"\n#%d\n" % round((int(m[1]) - start)/rate)
    events = re.sub(rb"\n#([0-9]+)\n", mapped, raw[:boundary])
    path.with_suffix(".vcd").write_bytes(events + b"\n#%d\n" % round(span/rate))

for pattern in ("random", "quantized"):
    for words in (425, 640):
        scale(Path(f"{pattern}_{words}.raw"), int(sys.argv[1]))
