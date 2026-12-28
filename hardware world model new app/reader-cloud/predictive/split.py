"""Keep the 55 nm design's fanout limit in the predictive library."""
import re
from math import ceil
from pathlib import Path
import sys

src=Path('base.v').read_text().replace(' signed [',' [')
top=sys.argv[1]
src=re.sub(r'\\(dot|slot)\[(\d+)\]\.(\w+) ',r'\1\2_\3 ',src)
if top=='stream':
    src=src.replace('(x_take)','(take_internal)')
    src=src.replace('  wire x_take;', '''  wire x_take;
  wire take_internal;
  BUFx12_ASAP7_75t_R take_driver(.A(take_internal),.Y(x_take));''')
pat=re.compile(r'  ICGx4_ASAP7_75t_R (\w+) \(\s+\.CLK\((\w+)\),\s+\.ENA\((.*?)\),\s+\.GCLK\((\w+)\),\s+\.SE\((\w+)\)\s+\);')
assert len(pat.findall(src))==src.count('  ICGx4_ASAP7_75t_R')
leaves=sinks=0
for old in list(pat.finditer(src)):
    inst,ck,en,net,se=old.groups()
    if inst=='root':
        continue
    count=src.count(f'.CLK({net})')
    assert count>0
    clone=[]
    for i in range(ceil(count/16)):
        target=net+'leaf'+str(i)
        clone.append(f'  wire {target};\n  ICGx4_ASAP7_75t_R {inst}leaf{i} (.CLK({ck}),.ENA({en}),.GCLK({target}),.SE({se}));')
        src=src.replace(f'.CLK({net})',f'.CLK({target})',16)
        leaves+=1
        assert 1<=src.count(f'.CLK({target})')<=16
    sinks+=count
    src=src.replace(old.group(),'\n'.join(clone))
print(top,leaves,'leaf gates for',sinks,'sinks')
Path('mapped.v').write_text(src)
