"""Clone the output data + tag integrated gate in groups of up to 16 flops."""
from pathlib import Path
from math import ceil
import re
path = Path('mapped.v')
text = path.read_text()
gate = re.compile(r'  ICGX4H7R (\w+) \(\s*\.CK\(clk\),\s*\.E\((\w+)\),\s*\.ECK\((\w+)\)\s*\);')
(inst,en,net), = gate.findall(text)
n = text.count('.CK('+net+')')
assert n in (44,76,77)
count = ceil(n/16)
cells = ''
for i in range(count):
    out = net+'leaf'+str(i)
    cells += f'  wire {out};\n  ICGX4H7R {inst}g{i} (.CK(clk),.E({en}),.ECK({out}));\n'
    text = text.replace('.CK('+net+')','.CK('+out+')',16)
text = gate.sub(lambda m:cells,text)
assert len(gate.findall(text))==count
path.write_text(text)
