"""Clip warmed replays and count clock edges on each physical endpoint."""
from pathlib import Path
import re
import sys

for raw in Path(sys.argv[1]).glob('*.raw'):
    header,*parts=re.split(rb"\n#([0-9]+)\n",raw.read_bytes())
    idle=raw.stem=="idle"
    cycles=2048 if idle else 4096
    names=("sender","receiver","dut") if idle else (("dut",) if raw.stem.startswith("checker_") else ("sender","receiver"))
    buf=bytearray(header)
    for tick,events in zip(parts[::2],parts[1::2]):
        t=int(tick)-int(parts[0])
        if t>=cycles*2000: break
        buf.extend(b"\n#%d\n"%t+events)
    else:
        raise ValueError("Missing end of VCD")
    buf.extend(b"\n#%d\n"%(cycles*2000))
    changes=buf[buf.index(b"$dumpvars"):].split(b"$end\n",1)[1]
    for name in names:
        key=re.search(rb"\$scope module "+name.encode()+rb" \$end\n\$var wire 1 (\S+) clk ",header)[1]
        assert changes.count(b"\n1"+key+b"\n")==cycles
        print(f"CLOCK {raw.stem} {name} edges={cycles}")
    raw.with_suffix(".vcd").write_bytes(buf)
