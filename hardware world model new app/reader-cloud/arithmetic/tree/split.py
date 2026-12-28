"""Clone each mapped clock gate so every gated net drives at most the requested number of DFFs."""
from pathlib import Path
import re,sys
from math import ceil
s=Path('mapped.v').read_text()
size=int(sys.argv[1])
# Rename the generated row hierarchy to make VCD names unambiguous.
s=re.sub(r'\\dot\[(\d+)\]\.(\w+) ',r'row\1_\2 ',s)
assert s.count('.Y(x_take)')==1
s=s.replace('(x_take)','(take_internal)')
s=s.replace('  wire x_take;', '''  wire x_take;
  wire take_internal;
  BUFX16H7R take_driver(.A(take_internal), .Y(x_take));''')

gates=re.compile(r'  ICGX4H7R (\w+) \(\s*\.CK\(clk\),\s*\.E\(([\w\[\]]+)\),\s*\.ECK\((\w+)\)\s*\);')
original=gates.findall(s)
assert len(original) in (13,14), len(original)
for inst,en,net in original:
    count=s.count(f'.CK({net})')
    assert 32<=count<=768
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
