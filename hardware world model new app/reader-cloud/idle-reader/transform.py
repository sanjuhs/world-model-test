"""Gate parity, or both data and parity. Split the mapped clock gates."""
from pathlib import Path
import re
import sys

name=sys.argv[1]
src=Path(__file__).resolve().parent
if name=='rtl':
    s=(src.parent/'reduction/fixed/reader.v').read_text()
    if sys.argv[2]=='both':
        assert s.count('rx_data <= decoded;')==1
        s=s.replace('rx_data <= decoded;','if(body) rx_data <= decoded;')
    Path('reader.v').write_text(s)
else:
    s=Path('synth.v').read_text()
    size=int(sys.argv[2])
    gates=re.compile(r'  ICGX4H7R (\w+) \(\s*\.CK\(clk\),\s*\.E\((\w+)\),\s*\.ECK\((\w+)\)\s*\);')
    original=gates.findall(s)
    assert len(original)==(2 if name=='both' else 1)
    for inst,en,net in original:
        count=s.count(f'.CK({net})')
        assert count==128,(inst,en,net,count)
        code=''
        for j in range((count+size-1)//size):
            out=f'{net}leaf{j}'
            code+=f'  wire {out};\n  ICGX4H7R {inst}leaf{j} (.CK(clk),.E({en}),.ECK({out}));\n'
            s=s.replace(f'.CK({net})',f'.CK({out})',size)
        s=gates.sub(lambda m:code if m[1]==inst else m[0],s)
    Path('synth.v').write_text(s)
