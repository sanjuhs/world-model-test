"""Divide each large gated bank across ICGs with a bounded load."""
from pathlib import Path
from math import ceil
from collections import Counter
import sys,re
path=Path('mapped.v')
text=path.read_text()
size=int(sys.argv[1])
gate=re.compile(r'  ICGX4H7R (\w+) \(\s*\.CK\((clk|mem_clk)\),\s*\.E\((\w+)\),\s*\.ECK\((\w+)\)\s*\);')
counts=Counter()
for match in tuple(gate.finditer(text)):
    inst,clk,en,net=match.groups()
    n=text.count('.CK('+net+')')
    counts[n]+=1
    cells=''
    for i in range(ceil(n/size)):
        out=net+'leaf'+str(i)
        cells += f'  wire {out};\n  ICGX4H7R {inst}g{i} (.CK({clk}),.E({en}),.ECK({out}));\n'
        text=text.replace('.CK('+net+')','.CK('+out+')',size)
    text=text.replace(match.group(0),cells)
print('Original fanouts',counts)
assert counts[60]>=72
path.write_text(text)
