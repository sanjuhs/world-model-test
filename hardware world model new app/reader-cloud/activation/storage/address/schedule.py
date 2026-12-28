"""Compile packed activation schedules, check exact geometry, and run RTL replay."""
import argparse
import csv
import io
from pathlib import Path
from functools import lru_cache
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def ceildiv(x, y):
    return (x+y-1)//y


def projections(model):
    layers, w, f = {8:(32,4096,14336), 14:(48,5120,13824)}[model]
    body = [('qkv', w+2048, w), ('out', w, w), ('gate_up', 2*f, w), ('down', w, f)]
    residual = model*10**9 - layers*sum(r*c for _, r, c in body)
    for name, r, c in body:
        yield name, layers, r, c, r*c
    yield 'head', 1, ceildiv(residual,w), w, residual


def model_schedule(model, groups, traces, joined):
    total_reads = total_fill = total_weights = 0
    summary = []
    for name, repeat, rows, cols, exact in projections(model):
        # This CPU reference walks linear 24-row by 64-column tiles.
        # The RTL instead walks 32-address pages using a predecoded descriptor.
        assert cols % 512 == 0
        columns = cols//64
        span = columns//8
        real_tiles = ceildiv(rows,24)*columns
        trios = ceildiv(real_tiles, 8*groups)
        assert 0 < span <= 28 and 0 < trios < 4096
        slots = groups*trios*8
        partial = dummy = counted = 0
        seen = set()
        toggles = changes = 0
        for gid in range(groups):
            descriptor = (gid%span, span, groups%span, trios)
            bases = []
            prev = None
            for t in range(trios):
                tile = 8*(t*groups+gid)
                row, col = divmod(tile, columns)
                assert col+8 <= columns and tile not in seen
                seen.add(tile)
                live = max(0,min(24,rows-24*row))
                counted += live*512
                dummy += int(live == 0)*8
                partial += int(0 < live < 24)*8
                base = col*12
                bases.append(base)
                assert base+95 < min(11*256,columns*12)
                if prev is not None:
                    toggles += (prev^base).bit_count()
                    changes += int(prev//256 != base//256)
                # Consecutive transitions within a chunk are included below.
                inner, banks = transition_counts(base)
                toggles += inner
                changes += banks
                prev = base+95
            series = tuple(bases)
            assert traces.setdefault(descriptor,series) == series
            if gid == groups-1:
                # Exercise a real row tail with the packed group. Limit the
                # joined subset to keep it fast, never truncate the last burst.
                n = min(11,trios)
                joined.append(((bases[-n]//96,span,groups%span,n),series[-n:]))
        assert len(seen)*8 == slots and dummy == slots-real_tiles
        assert counted == rows*cols and 0 <= counted-exact < cols
        total_weights += exact*repeat
        total_reads += trios*96*repeat
        total_fill += columns*12*repeat
        summary.append(dict(model_B=model,groups=groups,projection=name,repeats=repeat,
            rows=rows,cols=cols,weights=exact,span=span,stride=groups%span,
            trios=trios,reads_per_group=trios*96,partial_24row_tiles=partial,
            dummy_tiles=dummy,padded_weights=slots*24*64-exact,
            address_bit_flips=toggles,bank_changes=changes))
    assert total_weights == model*10**9
    prior = csv.DictReader((HERE.parent/'service.csv').read_text().splitlines())
    match = next(r for r in prior if int(r['model_B'])==model and int(r['groups'])==groups
                 and r['packed']=='1' and r['macro']=='256x128')
    assert (total_reads,total_fill) == (int(match['read_cycles']),int(match['fill_cycles']))
    print(f'{model}B {groups} groups, per group {total_reads} reads, {total_fill} writes')
    return summary


@lru_cache(None)
def transition_counts(base):
    return (sum((j^(j+1)).bit_count() for j in range(base,base+95)),
            (base+95)//256-base//256)


def replay(name, cases, extras=()):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)
        with (path/'trace.txt').open('w') as f:
            print(len(cases),file=f)
            for desc, bases in cases:
                print(*desc,file=f)
                print(*bases,file=f)
        subprocess.run(['iverilog','-g2012','-s',name,'-o','tb',HERE/(name+'.sv'),
                        HERE/'address_seq.v',*extras],cwd=d,check=True,timeout=30)
        subprocess.run(['vvp','tb'],cwd=d,check=True,timeout=120)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    opt = p.parse_args()
    traces, joined = {}, []
    rows = [r for m,g in ((8,48),(14,96)) for r in model_schedule(m,g,traces,joined)]
    out = io.StringIO()
    writer = csv.DictWriter(out,fieldnames=rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    table = HERE/'schedule.csv'
    if opt.save:
        table.write_text(out.getvalue())
    else:
        assert table.read_text()==out.getvalue()
    replay('test_address',list(traces.items()))
    ctrl = HERE.parent/'controller'
    replay('test_chain',joined,[ctrl/'feeder.v',ctrl/'group.v',ctrl/'ring.v',ctrl/'../../share.v'])


if __name__ == '__main__':
    main()
