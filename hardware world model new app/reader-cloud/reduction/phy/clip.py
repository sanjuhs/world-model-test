"""Isolate the complete steady-state window and count real replay edges."""
from pathlib import Path
import csv,re
import sys

folder=Path(sys.argv[1])
rows=[]
for period in [138,196]:
    modes=['quiet'] if period==138 else []
    for mode in modes+['random','quantized','mixed','escapes','maskwalk']:
        tag=f'{mode}_{period}'
        check=(folder/(tag+'.check')).read_text()
        payload=0 if mode=='quiet' else 208896
        cycles=period*12
        count=12 if mode=='quiet' else 24
        assert f'WINDOW mode={mode} period={period} cycles={cycles} payload_bits={payload} escapes=0' in check
        assert f'PASS mode={mode} words={136*count} frames={count} commits={count}' in check
        text=(folder/(tag+'.raw')).read_bytes()
        first=re.search(rb'^#(\d+)$',text,re.M)
        header=text[:first.start()]
        assert b'\n\t1ps\n' in header
        start=int(first[1])
        extent=cycles*2000
        out=bytearray(header)
        position=first.start()
        stop=None
        for match in re.finditer(rb'^#(\d+)$',text,re.M):
            delta=int(match[1])-start
            out.extend(text[position:match.start()])
            if delta>=extent:
                stop=delta
                break
            out.extend(b'#%d'%delta)
            position=match.end()
        assert stop is not None
        out.extend(b'#%d\n'%extent)
        events=out[out.index(b'$dumpvars'):].split(b'$end\n',1)[1]
        def signal(scope,name):
            block=header.split(b'$scope module '+scope+b' $end\n')[1].split(b'$scope',1)[0]
            return re.search(rb'^\$var wire \d+ (\S+) '+name+rb' ',block,re.M)[1]
        def rises(scope,name):
            return events.count(b'\n1'+signal(scope,name)+b'\n')
        tx=rises(b'sender',b'clk')
        rx=rises(b'receiver',b'clk')
        commits=rises(b'receiver',b'commit')
        starts=rises(b'receiver',b'rx_start')
        assert tx==rx==cycles,(tx,rx,cycles)
        assert starts==commits==(0 if mode=='quiet' else 12),(mode,starts,commits)
        assert rises(b'receiver',b'rx_error')==0
        (folder/(tag+'.vcd')).write_bytes(out)
        rows.append(dict(mode=mode,period=period,cycles=cycles,payload_bits=payload,
            tx_rises=tx,rx_rises=rx,starts=starts,commits=commits,checked_words=136*count))
        print(folder.name,tag,cycles,commits,flush=True)
with (folder/'audit.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
