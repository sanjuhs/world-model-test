"""Divide the single synthesized hold-bank enable among four 15-bit groups."""
from pathlib import Path
import re
import sys

size=int(sys.argv[1])
s=Path('synth.v').read_text().replace(' signed [',' [')
gate=re.compile(r'  ICGX4H7R (\w+) \(\s*\.CK\(clk\),\s*\.E\((\w+)\),\s*\.ECK\((\w+)\)\s*\);')
inst,en,net=gate.findall(s)[0]
assert s.count('  ICGX4H7R ')==1
count=s.count(f'.CK({net})')
assert count==60,count
code=[]
for index in range((count+size-1)//size):
    out=f'{net}leaf{index}'
    code.append(f'  wire {out};\n  ICGX4H7R {inst}leaf{index} (.CK(clk),.E({en}),.ECK({out}));')
    s=s.replace(f'.CK({net})',f'.CK({out})',size)
Path('synth.v').write_text(gate.sub('\n'.join(code),s))
