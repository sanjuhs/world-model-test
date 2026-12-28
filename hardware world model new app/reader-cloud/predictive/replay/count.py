"""Match gate, FF and input clock VCD identifiers and count observed rising edges."""
from pathlib import Path
from collections import Counter
import csv,hashlib,re,os

TOPS=('stream','fold','packer','bridge')
WAVES={'stream':('random','quantized','quiet'),'fold':('random','quantized','quiet'),
       'packer':('random','quiet'),
       'bridge':('random','quantized','quiet','random_138','quantized_138')}


def saved(path,rows):
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def sources(text):
    # Reconnect each FF clock pin through inserted clock buffers.
    buffers={}
    leaf={}
    pins={}
    cells=re.findall(r'^\s*(DFF\w+|ICG\w+|BUF\w+)_ASAP7_75t_R\s+(\w+)\s*\(([^;]+)\);',text,re.M)
    for kind,name,body in cells:
        nets=dict(re.findall(r'\.(\w+)\(([^()]*)\)',body))
        if kind.startswith('DFF'):
            pins[name]=nets['CLK']
        elif kind.startswith('ICG'):
            leaf[nets['GCLK']]=name
        elif 'Y' in nets:
            buffers[nets['Y']]=nets['A']
        else:
            assert name.startswith('clkload'),name
    for name,net in pins.items():
        seen=set()
        while net in buffers:
            assert net not in seen
            seen.add(net)
            net=buffers[net]
        assert net in leaf or net in ('clk','slow_clk'),(name,net)
        pins[name]=leaf.get(net,net)
    return pins


def traces(top,netlist,folder):
    text=netlist.read_text()
    dffs=set(re.findall(r'^\s*DFF\w*_ASAP7_75t_R\s+(\w+)\s*\(',text,re.M))
    gates=set(re.findall(r'^\s*ICG\w*_ASAP7_75t_R\s+(\w+)\s*\(',text,re.M))
    routes=sources(text)
    assert dffs==set(routes) and gates
    for mode in WAVES[top]:
        path=folder/(mode+'.vcd')
        with path.open('rb') as f:
            stack=[]
            root={}
            icg={}
            sinks=Counter()
            observed={}
            header=[]
            for line in f:
                if not stack:
                    header.append(line)
                if line.startswith(b'$scope'):
                    stack.append(line.split()[2].decode())
                if line.startswith(b'$upscope'):
                    stack.pop()
                if line.startswith(b'$enddefinitions'):
                    break
                if not line.startswith(b'$var wire 1 '):
                    continue
                key,n=line.split()[3:5]
                cell=stack[-1]
                if len(stack)==2 and n in (b'clk',b'slow_clk'):
                    root[n.decode()]=key
                if n==b'CLK' and cell in dffs:
                    sinks[key]+=1
                    observed[cell]=key
                if n==b'GCLK' and cell in gates:
                    icg[cell]=key
            assert re.search(rb'\$timescale\s+1ps\s+\$end',b''.join(header))
            assert set(observed)==dffs and gates==set(icg)
            assert len(dffs)==sum(sinks.values()) and len(set(icg.values()))==len(icg)
            gated=set(icg.values())
            clocks=set(root.values())
            fanout=Counter(routes.values())
            assert gates-set(fanout)==({'root'} if top=='packer' else set())
            assert clocks and not (clocks&gated)
            trace=clocks|gated|set(sinks)
            stamps={k:[] for k in trace}
            values={}
            rises=Counter()
            first=last=None
            for line in f:
                if line[0]==35:
                    last=int(line[1:])
                    if first is None:
                        first=last
                elif line[0] in b'01xz':
                    key=line[1:-1]
                    if key in trace:
                        assert line[0] in b'01'
                        if values.get(key)==48 and line[0]==49:
                            rises[key]+=1
                            stamps[key].append(last)
                        values[key]=line[0]
            assert trace==set(values)
        h=hashlib.sha256()
        source={**icg,**root}
        for name in sorted(dffs):
            assert stamps[observed[name]]==stamps[source[routes[name]]]
            h.update(f'{name}:{routes[name]}:{stamps[observed[name]]}\n'.encode())
        n=rises[root['clk']]
        m=rises[root['slow_clk']] if top=='bridge' else n
        assert n*(2000 if top=='bridge' else 6000)==last-first==6000*m
        root_rises=rises[icg['root']] if top=='packer' else 0
        yield dict(top=top,mode=mode,scope='pace/dut' if top=='bridge' else 'tb/dut',
              first_ps=first,last_ps=last,duration_ps=last-first,clk_rises=n,slow_cycles=m,
              gates=len(gates),dffs=len(dffs),gated=sum(fanout[k] for k in gates),
              max_leaf_fanout=max(fanout[k] for k in gates),memory_root_rises=root_rises,
              gated_ff_rises=sum(fanout[k]*rises[icg[k]] for k in gates),
              all_ff_rises=sum(sinks[k]*rises[k] for k in sinks),ff_edges_sha256=h.hexdigest())


def checks(top,folder):
    for path in sorted(folder.glob('*.test.log')):
        lines=path.read_text().splitlines()
        verdict,=[line for line in lines if line.startswith('PASS')]
        yield dict(top=top,case=path.name.split('.')[0],verdict=verdict)


def archive(top,netlist,folder):
    data=list(traces(top,netlist,folder))
    replay=list(checks(top,folder))
    assert len(replay)==dict(stream=10,fold=19,packer=7,bridge=5)[top]
    saved(folder/'edges.csv',data)
    saved(folder/'checks.csv',replay)
    digest=hashlib.sha256(netlist.read_bytes()).hexdigest()
    saved(folder/'input.csv',[dict(top=top,bytes=netlist.stat().st_size,sha256=digest)])
    print(top,len(replay),'scenarios,',len(data),'VCD windows')


if __name__=='__main__':
    archive(os.environ['TOP'],Path(os.environ['NETLIST']),Path.cwd())
