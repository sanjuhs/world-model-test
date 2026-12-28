"""Extract the second complete replay from each integrity checker VCD."""
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
trace = (root/"gate.log").read_text()
for pattern in ("random","quantized"):
    for target in (0,1):
        cycles=int(re.search(f"WINDOW mode={pattern} target={target} cycles=([0-9]+)",trace)[1])
        assert cycles==(2048 if target else 690)
        source=root/f"{pattern}_{target}.raw"
        parts=re.split(rb"\n#([0-9]+)\n",source.read_bytes())
        out=bytearray(parts[0])
        for when,values in zip(parts[1::2],parts[2::2]):
            t=int(when)-int(parts[1])
            if t>=2000*cycles:
                break
            out.extend(b"\n#%d\n"%t+values)
        else:
            raise ValueError("Missing simulation drain")
        key=re.search(rb"\$var wire 1 (\S+) clk ",parts[0])[1]
        assert out.count(b"\n1"+key+b"\n")==cycles
        source.with_suffix(".vcd").write_bytes(out+b"\n#%d\n"%(2000*cycles))
