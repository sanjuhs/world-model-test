"""Offline mapping of 24-row by 512-column chunks onto a forward reduction ring."""
from itertools import groupby
from math import ceil, gcd


def plan(rows,cols,g):
    """Return [physical_group][trio] = (row block, input column chunk).

    Row ceil(rows/24) denotes dummy weights consuming an existing column.
    Column identifiers are global. Write the first run to slot 0 and a
    possible second run to slot 1. Column numbers need not be ascending.
    """
    if rows<=0 or cols%512 or not 0<cols//512<g:
        raise ValueError('expected positive rows and fewer 512-column chunks than groups')
    r,q=ceil(rows/24),cols//512
    divis=gcd(g,q)
    phases=q//divis
    arcs=g//divis
    trios=ceil(r*q/g)
    if phases==1:
        # Complete rings of groups without a split row.
        return [[(min(r,t*(g//q)+k//q), k%q) for t in range(trios)] for k in range(g)]

    # A supercycle walks phases*g group positions. Each of its arcs spans
    # q physical neighbors. A phase is one full lap of the ring.
    shift=q-g%q
    turns=g//(shift*(phases-1))
    if not turns:
        # For 64 groups, 28 columns: six forward shifts of 20 would switch
        # some owners twice. Move the boundary backwards six times by eight.
        if (g,q)!=(64,28):
            raise ValueError('switch bound not established for this geometry')
        turns=1
        shift=-(g%q)
    turns=min(turns,ceil(r/arcs))
    whole,extra=divmod(r,arcs)
    # Choose which starts get the remainder. A quarter turn in the 48/28
    # case lowers the slowest peak in the tested 171-block down projection.
    rotate=arcs//4 if (g,q)==(48,28) else 0
    groups=[[] for _ in range(g)]
    origin=row=0
    for i in range(turns):
        repeats=(i+1)*whole//turns-i*whole//turns
        for block in range(arcs):
            # Every group serves phases consecutive spatial arc starts.
            # Distribute the extra rows evenly around these starts so loads
            # differ by at most one. The traversal itself is in time order.
            pos=block*phases%arcs
            size=repeats
            if i==0:
                size+=((pos+1)*extra+rotate)//arcs-(pos*extra+rotate)//arcs
            for part in range(q):
                phase,j=divmod(block*q+part,g)
                k=(origin+j)%g
                boundary=phase*shift
                if shift<0:
                    boundary+=2*q
                    col=(j-(g if j>=boundary else 0))%q
                else:
                    # The global cut moves monotonically. No group changes
                    # column more than once across all turns in a projection.
                    col=(k+(g if k<origin+boundary else 0))%q
                groups[k].extend((y,col) for y in range(row,row+size))
            row+=size
        origin+=shift*(phases-1)
    assert row==r
    for seq in groups:
        assert trios-1<=len(seq)<=trios and seq
        if len(seq)<trios:
            seq.append((r,seq[-1][1]))
        assert len(list(groupby(seq,key=lambda p:p[1])))<=2
    return groups
