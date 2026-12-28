"""Form equivalent enabled data registers and split gates by clock domain."""
import sys,re
from pathlib import Path
from math import ceil

mode,size=sys.argv[1],int(sys.argv[2])
src=Path(__file__).resolve().parents[2]
if mode=='rtl':
    s=(src/'bridge-eco/bridge.v').read_text()
    s=s.replace('captured <= rx_data;', 'if (rx_valid) captured <= rx_data;')
    if size==1:
        s=s.replace('staged[128*k +:128] <=', 'if (incoming) staged[128*k +:128] <=')
    Path('bridge.v').write_text(s)
    if size<0: Path('bridge.v').write_text((src/'bridge-eco/bridge.v').read_text())
    sys.exit()
s=Path('mapped.v').read_text()
gates=re.compile(r'  ICGX4H7R (\w+) \(\s*\.CK\((\w+)\),\s*\.E\(([^)]+)\),\s*\.ECK\((\w+)\)\s*\);')
original=gates.findall(s)
assert len(original)==int(mode), len(original)
for inst,clk,en,net in original:
    count=s.count(f'.CK({net})')
    assert count==128 and clk in ('clk','slow_clk')
    code=''
    for j in range(ceil(count/size)):
        out=f'{net}leaf{j}'
        code+=f'  wire {out};\n  ICGX4H7R {inst}leaf{j} (.CK({clk}),.E({en}),.ECK({out}));\n'
        s=s.replace(f'.CK({net})',f'.CK({out})',size)
    s=gates.sub(lambda m:code if m[1]==inst else m[0],s)
    print(f'{clk} {count} sinks split into {ceil(count/size)} gates')
assert all("leaf" in inst and 0<s.count(f".CK({net})")<=size for inst,clk,en,net in gates.findall(s))
Path('synth.v').write_text(s.replace(' signed [',' ['))
