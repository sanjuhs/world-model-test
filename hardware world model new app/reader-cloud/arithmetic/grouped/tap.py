"""Branch x_take from the enable driver, preserving delay cells for local sinks."""
from pathlib import Path
import re
text=Path('../gates.v').read_text()
cells=[(k,i,dict(re.findall(r'\.(\w+)\(([^)]+)\)',pins))) for k,i,pins in re.findall(r'^ (\w+) (\w+) \(([^;]+);',text,re.M)]
sink=[(inst,pin) for _,inst,pins in cells for pin,n in pins.items() if n=='x_take' and pin!='Y']
net='x_take'
for depth in range(25):
    (typ,inst,pins),=[x for x in cells if x[2].get('Y')==net]
    if not typ.startswith(('BUF','DLY')):
        break
    if net=='x_take':
        out=inst
        last_in=pins['A']
    net=pins['A']
assert depth>0 and depth<24 and re.fullmatch(r'\w+',net)
print('upstream',typ,inst,net,'stages',depth,'sinks',sink)
lines=[]
if sink:
    lines+=['make_net take_internal','set nets [get_nets take_internal*]',
        'if {[llength $nets]!=1} {error "ambiguous output fork"}',
        'set internal [get_full_name [lindex $nets 0]]']
    for node,pin in [(out,'Y')]+sink:
        lines.extend([f'disconnect_pin x_take {node}/{pin}',f'connect_pin $internal {node}/{pin}'])
    lines.extend(['make_instance take_driver BUFX16H7R',
               f'set loc [[[ord::get_db_block] findInst {inst}] getLocation]',
               'set um [list [expr {[lindex $loc 0]/1000.}] [expr {[lindex $loc 1]/1000.}]]',
               'place_inst -name take_driver -location $um -status PLACED',
               f'connect_pin {net} take_driver/A','connect_pin x_take take_driver/Y'])
else:
    # The last buffer has no internal fanout, move only its input.
    lines.extend([f'disconnect_pin {last_in} {out}/A',f'connect_pin {net} {out}/A'])
Path('fork.tcl').write_text('\n'.join(lines)+'\n')
