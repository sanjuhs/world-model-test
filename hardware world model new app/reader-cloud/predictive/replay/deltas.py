"""Check ICG events independently against VCD positive-edge timestamps."""
from collections import defaultdict


def clock(vcd):
    out=defaultdict(list)
    pin={}
    with vcd.open('rb') as f:
        for line in f:
            if line.startswith(b'$scope'):
                scope=line.split()[2].decode()
            if line.startswith(b'$enddefinitions'):
                break
            if line.startswith(b'$var wire 1 ') and line.split()[4]==b'GCLK':
                pin[line.split()[3]]=scope
        for line in f:
            if line.startswith(b'#'):
                t=int(line[1:])
            elif line.startswith(b'1') and line[1:-1] in pin:
                out[pin[line[1:-1]]].append(t)
    return out


def observed(folder,ref):
    data=defaultdict(list)
    for s in (folder/'diagnostic.log').read_text().splitlines():
        if s.startswith('GATE,'):
            _,t,gate=s.split(',')
            if 1194000<=int(t)<5898000:
                data[gate].append(int(t))
    assert len(data)==293 and data==ref
    return data
