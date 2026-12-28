"""Keep parity/control logic before the outgoing buffer, separate pin loading."""
from pathlib import Path
import re,sys

path=Path('synth.v')
strength=int(sys.argv[1])
s=path.read_text()
head,body=s.split('  wire rx_error;')
targets=['rx_valid','rx_start','rx_error']+[f'rx_data[{i}]' for i in range(128)]
lines=['  wire [127:0] internal_data;', '  wire internal_valid, internal_start, internal_error;']
for i,t in enumerate(targets):
    v=t.replace('rx_', 'internal_')
    assert body.count('.Q('+t+')')==1
    body=body.replace('('+t+')','('+v+')')
    lines.append(f'  BUFX{strength}H7R drv{i} (.A({v}),.Y({t}));')
# Keep the original output-register topology, upgrading Q drive.
def upgrade(m):
    return m[0].replace('DFFQX1H7R','DFFQX3H7R') if '.Q(internal_' in m[0] else m[0]
body=re.sub(r'  DFFQX1H7R [^;]+;',upgrade,body)
assert body.count('DFFQX3H7R')==131
path.write_text(head+'  wire rx_error;\n'+'\n'.join(lines)+'\n'+body)
