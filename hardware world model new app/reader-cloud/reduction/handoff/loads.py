"""Buffer every slow output and constrain a loaded receiver boundary."""
from pathlib import Path
import re,sys
p=Path('synth.v')
s=p.read_text()
before,after=s.split('  wire abort;')
code=''
for name,n in [('staged',384),('valid',3),('start',3),('abort',1)]:
    bus='' if n==1 else f'[{n-1}:0] '
    code+=f'  wire {bus}old_{name};\n'
    after=re.sub(r'\b'+name+r'\b','old_'+name,after)
    for i in range(n):
        v=name+(f'[{i}]' if n>1 else '')
        code+=f'  BUFX16H7R drive_{name}_{i} (.A(old_{v}),.Y({v}));\n'
p.write_text(before+'  wire abort;\n'+code+after)
with Path('bridge.sdc').open('a') as f:
    f.write("""
set_input_delay -clock fast -max 1.05 [get_ports rx*]
set_input_transition -min 0.050 [get_ports rx*]
set_input_transition -max 0.520 [get_ports rx*]
set_load 0.10 [all_outputs]
set_load 0.20 [get_ports abort]
""")
