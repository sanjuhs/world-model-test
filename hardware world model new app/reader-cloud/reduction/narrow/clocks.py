"""Independent clock-edge validation from the functional gate netlist VCD."""
from collections import Counter
from pathlib import Path
import re


def count(folder: Path, activity):
    with (folder / (activity + '.vcd')).open() as vcd:
        gates = set()
        sinks = Counter()
        clk = None
        # Only CK inputs on DFF cells count. ICG clock inputs also use CK.
        ff = set(re.findall(r'^ DFFQ\w+ (\w+) ', (folder/'gates.v').read_text(), re.M))
        assert len(ff) in (658,661,980)
        for line in vcd:
            if line.startswith('$scope module '):
                module = line.split()[2]
            if line.startswith('$enddefinitions'):
                break
            if not line.startswith('$var wire 1 '):
                continue
            symbol, name = line.split()[3:5]
            if name == 'clk' and clk is None:
                clk = symbol
            if name == 'ECK':
                gates.add(symbol)
            if name == 'CK' and module in ff:
                sinks[symbol] += 1
        assert sum(sinks.values()) == len(ff)
        assert gates <= set(sinks)
        track = set(sinks) | {clk}
        values, edges = {}, Counter()
        for line in vcd:
            if line[0] in '01xz' and line[1:-1] in track:
                k = line[1:-1]
                assert line[0] in '01'
                if values.get(k) == '0' and line[0] == '1':
                    edges[k] += 1
                values[k] = line[0]
    assert edges[clk] == 274
    assert all(edges[k] == 274 for k in set(sinks) - gates)
    return dict(activity=activity, gates=len(gates), flops=len(ff),
                gated_flops=sum(sinks[k] for k in gates),
                max_fanout=max((sinks[k] for k in gates), default=0),
                gated_rises=sum(sinks[k] * edges[k] for k in gates),
                all_flop_rises=sum(sinks[k] * edges[k] for k in sinks),
                full_clock_rises=len(ff) * edges[clk])


def boundary(folder,mode):
    """Count toggles only on 36 payload wires and valid with extra load."""
    header,activity=(folder/(mode+'.vcd')).read_text().split('$enddefinitions')
    def symbol(port):
        return re.escape(re.search(r'^\$var wire \d+ (\S+) '+port+r' ',header,re.M)[1])
    words=[int(v,2)&((1<<36)-1) for v in
           re.findall(r'^b(\w+) '+symbol('out_value')+'$',activity,re.M)]
    changes=sum((x^y).bit_count() for x,y in zip(words,words[1:]))
    enables=len(re.findall('^[01]'+symbol('out_valid')+'$',activity,re.M))-1
    assert words and enables>=0
    return dict(data_flips=changes,valid_flips=enables)
