"""Clock-stop sensitivities, retaining leakage. All group voltages stay on."""
from system_cost import scenario,anchor,CASES,engine,fold,packer,ETA,TT,BRIDGE,HERE,save,pick
from gate import schedule
from budget import basecase

def clockable(r,leak='leakage_mW'):
    return float(r['total_mW'])-float(r[leak])

def policies(m,g,layout,front):
    b,old_t,old_e,n,work,_=anchor(m,g,front,'tap16')
    t,rail,n2,_=scenario(m,g,layout,front,'tap16',trials=True)
    _,prime_free,_,_=basecase(m,g)
    assert (n==n2).all()
    s=schedule(m,g)
    gaps=prime_free-n*(s['weight_ms']*b['padded_B']/m+s['dispatch_ms'])
    fill=n*int(work['fill_cycles'])*6e-6
    assert gaps.min()>0
    used=n*b['trios']*137*6e-6
    # Physical clocks are distinct. Bridge fast and slow branches may
    # run until drained, and attention may occupy the arithmetic engines.
    # Turning them both off is an extra architectural assumption.
    assert (old_t-gaps-fill>=used).all()
    bridge=clockable(pick(BRIDGE,variant='retimed',corner='tt',activity='quiet'))
    macs=9*clockable(engine('quiet'))
    output=9*clockable(fold('quiet'))+clockable(packer('quiet'),'leak_mW')
    for name,btime,mtime,otime in [
        ('continuous',0,0,0),('bridge_gaps',gaps,0,0),
        ('bridge_mac_gaps',gaps,gaps,0),
        ('bridge_mac_fill',gaps+fill,gaps+fill,0),
        ('private_clocks',gaps+fill,gaps+fill,gaps+fill),
        ('shared_compute',gaps+fill,fill,gaps+fill)]:
        def save_mw(window,cost,den):
            return (n*0+window).sum()*cost*g/(ETA*den.sum())
        a=save_mw(btime,bridge,t)
        bmac=save_mw(mtime,macs,t)
        c=save_mw(otime,output,t)
        # The published comparison included the old 32-bit hop fee.
        fee=int(work['ring_byte_hops'])*8e-9*.2
        original=(old_e.sum()+n.sum()*fee)/old_t.sum()/ETA
        base=rail.sum()/t.sum()/ETA
        prior_cut=save_mw(btime,bridge,old_t)+save_mw(mtime,macs,old_t)
        yield dict(model_B=m,groups=g,layout=layout,front=front,policy=name,
                   raw_utilization=used.sum()/old_t.sum(),eligible_fraction=gaps.sum()/old_t.sum(),
                   fill_fraction=fill.sum()/old_t.sum(),prior_input_W=original,
                   prior_saved_mW=prior_cut,prior_parked_W=original-prior_cut*.001,
                   bridge_saved_mW=a,engines_saved_mW=bmac,output_saved_mW=c,
                   continuous_W=base,parked_W=base-(a+bmac+c)*.001,
                   aggregate_tps=512000/t.mean())

def sweep():
    for m,g in CASES:
        for front in ('quantized','random'):
            yield from policies(m,g,'original' if g==72 else 'ordered',front)

if __name__=='__main__':
    save(HERE/'park.csv',list(sweep()))
