"""Keep the second complete periodic replay only and audit the clock edges."""
from pathlib import Path
import re
import sys

work = Path(sys.argv[1])
report=(work/"gate.log").read_text()
for pattern in ("random","quantized"):
    for target in (0,1):
        match = re.search(f"WINDOW mode={pattern} target={target} cycles=(\\d+) payload_bits=87040 escapes=(\\d+)",report)
        cycles,escapes = map(int, match.groups())
        assert cycles == (2048 if target else 685+escapes)
        path = work / f"{pattern}_{target}.raw"
        parts = re.split(rb"\n#([0-9]+)\n",path.read_bytes())
        header,begin = parts[0],int(parts[1])
        assert b"\n\t1ps\n" in header
        extent = 2000*cycles
        buf = bytearray(header)
        for t,segment in zip(parts[1::2],parts[2::2]):
            delay=int(t)-begin
            if delay>=extent: break
            buf.extend(b"\n#%d\n"%delay+segment)
        else:
            raise ValueError("Missing simulation drain")
        buf.extend(b"\n#%d\n"%extent)
        events=buf[buf.index(b"$dumpvars"):].split(b"$end\n",1)[1]
        for name in ("sender","receiver"):
            key=re.search(rb"\$scope module "+name.encode()+rb" \$end\n\$var wire 1 (\S+) clk ",header)[1]
            assert events.count(b"\n1"+key+b"\n")==cycles
        path.with_suffix(".vcd").write_bytes(buf)
        print(f"AUDIT mode={pattern} target={target} clocks_per_endpoint={cycles} duration_ps={extent}")
