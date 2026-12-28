"""Clone each mapped clock gate so every gated net drives at most the requested number of DFFs."""
from pathlib import Path
import re,sys
from math import ceil
s=Path('mapped.v').read_text()
size=int(sys.argv[1])
gates=re.compile(r'  ICGX4H7R (\w+) \(\s*\.CK\(clk\),\s*\.E\(([\w\[\]]+)\),\s*\.ECK\((\w+)\)\s*\);')
original=gates.findall(s)
assert len(original) in (6, 15), len(original)
for inst,en,net in original:
    count=s.count(f'.CK({net})')
    assert count in (34,35,45,63,112,120,128,144,160,208,384)
    clones=ceil(count/size)
    code=''
    for j in range(clones):
        out=f'{net}leaf{j}'
        code+=f'  wire {out};\n  ICGX4H7R {inst}leaf{j} (.CK(clk),.E({en}),.ECK({out}));\n'
        s=s.replace(f'.CK({net})',f'.CK({out})',size)
    s=gates.sub(lambda m:code if m[1]==inst else m[0],s)
    print(f'{count} sinks split into {clones} gates')
assert all("leaf" in inst and 0 < s.count(f".CK({net})") <= size for inst,en,net in gates.findall(s))
Path('mapped.v').write_text(s)
