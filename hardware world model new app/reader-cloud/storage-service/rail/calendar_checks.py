"""Independent consumer-side reconstruction of the scheduled read and wake times."""
from collections import defaultdict
from rail import Run,SRC,FIRST,SWAP,END,REGION,calendar
from schedule import save


def expected():
    # Count cumulative dense TX bytes against the 16-byte ROM line boundary,
    # without using the scheduling function. Each marker consumes one byte.
    consumed=lines=0
    edges=[]
    for slot in range(6300):
        consumed+=1 if slot%138==0 else 16
        if consumed>16*lines:
            edges.append(slot)
            lines+=1
    return [(j,2*(t-edges[6144])) for j,t in enumerate(edges)
            if FIRST<=2*(t-edges[6144])+SWAP<END]


def verify(policy):
    c=Run(policy=policy)
    request=calendar(c)
    observed=defaultdict(list)
    for i,times in enumerate(request):
        for t in times:
            observed[t-SWAP].append(i)
    for line,t in expected():
        hot=(line<6144 or policy=='quiet')
        pair=2*(line%3)+(0 if hot else 6)
        assert observed.pop(t)==[g*12+pair+b for g in range(REGION) for b in range(2)]
    assert not observed
    for i,times in enumerate(request):
        new=i%12>=6
        wake=c.wake(i)-SWAP if new and policy!='quiet' else None
        if new and times:
            assert wake<=min(times)-SWAP-8
        step=min((b-a for a,b in zip(times,times[1:])),default=None)
        assert step is None or step>=6
        yield dict(policy=policy,group=i//12+c.region,bank=i%12,state='next' if new else 'current',
                   wake_ns=wake if new else '',reads=len(times),
                   first_read_ns=min(times)-SWAP if times else '',
                   last_read_ns=max(times)-SWAP if times else '',
                   min_cycle_ns=step if step else '')


if __name__=='__main__':
    save(SRC/'events.csv',(r for p in ('local4','serial','sync','quiet') for r in verify(p)))
