"""Replace TX and RX boundary buffers inside the prior ICsprout55 array."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import numpy as np

import cells as u
from cells import a,HERE
from handoff import crossings

def params(tag):
    nominal=tag=='tt'
    if nominal:
        return replace(a.TT,sample_ps=475,capture_ps=400,earliest_ps=300,latest_ps=401)
    else:
        assert tag=='ss'
        return replace(a.SS,sample_ps=665,capture_ps=540,earliest_ps=528,latest_ps=699)

def make(c,variant,bits):
    nominal=c.corner=='tt'
    if variant=='control':
        return a.deck(c,bits)
    c=replace(c,earliest_ps=156 if nominal else 222,latest_ps=195 if nominal else 287)
    d=a.deck(c,bits)
    high=c.core
    low=u.PVT[c.corner][2]
    # The published endpoint port data use 10-90% slew and 50% arrival.
    rise=(80 if nominal else 120)/.8
    d=d.replace('.subckt sense pad ref ck q v','.subckt sense pad ref ck q v l')
    raw=variant.startswith('tap_')
    output='Xbuf hb q v l down'
    if raw:
        # Use both complementary NOR outputs and remove high-side buffers.
        _,m,n,k=variant.split('_')
        output=f'''Xn_dr q hb 0 0 nm1p2_svt_lp w=360n l=60n mr={int(n)}
Xp_dr q hb l l pm1p2_svt_lp w=720n l=60n mr={int(m)}
Xa_dr l h q 0 nm1p2_svt_lp w=360n l=60n mr={int(k)}'''
    d=d.replace('Xbuf hb q v inv mult=2',output)
    d=d.replace(' rx_core sense',' rx_core rx_lo sense')
    ext=f'Vtx_lo tx_lo 0 {low}\nVrx_lo rx_lo 0 {low}\n'+u.up('stack')+'\n'+('' if raw else u.down(variant))+'\n'
    d=d.replace('.subckt hold',ext+'.subckt hold')
    d=d.replace('i(vrefbias) v(ref)','i(vrefbias) i(vtx_lo) i(vrx_lo) v(ref)')
    edges=a.PRE+np.arange(0,len(bits)+16,4)*a.UI
    seq=bits[np.arange(-a.WARM,len(bits)+8)%len(bits)]
    for j in range(c.lanes):
        for p in range(4):
            z=f'{p}_{j}'
            cq=c.earliest_ps+(c.latest_ps-c.earliest_ps)*((13*j+3*p)%c.lanes)/max(1,c.lanes-1)
            wave=[f'Vd{z} d{z} 0 PWL(0 0']
            old=0
            for v,t in zip(seq[p::4,j],edges-c.select_ps+cq,strict=True):
                if v!=old:
                    wave.append(f'+ {t-rise/2:.3f}p {old*low} {t+rise/2:.3f}p {v*low}')
                    old=v
            src='\n'.join(wave)+')' if len(wave)>1 else f'Vd{z} d{z} 0 0'
            x=f'Vd{z} d{z} 0 PWL'
            y=f'Xj{z} x{z} b{z} tx_mux inv mult=2'
            begin,end=d.index(x),d.index(y)+len(y)
            d=d[:begin]+src+f'\nXi{z} d{z} b{z} tx_mux tx_lo up'+d[end:]
    assert d.count('tx_lo up')==4*c.lanes and d.count('rx_lo sense')==4*c.lanes
    return d

def pin_metrics(c,bits,w):
    n=c.lanes
    t=w[:,0]*1e12
    q=w[:,13+n:]/c.core
    start=a.PRE+a.UI*a.WARM
    levels=np.arange(len(bits))
    launch=start+a.UI*levels+c.sample_ps+a.skew(c,levels)
    prior=launch[3::4]+c.capture_ps-4*a.UI
    hits,slews=[],[]
    errors,toggles=0,0
    for p in range(4):
        for j in range(n):
            x=q[:,p*n+j]
            by_level=[crossings(t,x,level) for level in (.1,.50,.9)]
            for group,idx in enumerate(range(p,len(bits),4)):
                ref=prior[group]+p*a.UI
                begin=launch[idx]
                changes=[v[(v>=begin)&(v<begin+2000)]-ref for v in by_level]
                toggle=int(bits[idx,j]!=bits[idx-4,j])
                toggles+=toggle
                if any(len(v)!=toggle for v in changes):
                    errors+=1
                elif toggle:
                    hits.append(changes[1][0])
                    slews.append(abs(changes[0][0]-changes[2][0]))
    active=(t>=start)&(t<start+len(bits)*500)
    return dict(toggles=toggles,transition_errors=errors,
                first_ps=min(hits,default=None),last_ps=max(hits,default=None),
                slew_min_ps=min(slews,default=None),slew_max_ps=max(slews,default=None),
                low_excursion=max(0,-q[active].min()),high_excursion=max(0,q[active].max()-1))

def one(case,bits=None):
    corner,variant,pattern,n,load,step=case
    c=replace(params(corner),nbytes=2,lanes=n,pattern=pattern,output_fF=load,step_ps=step)
    if bits is None:
        bits=a.payload(c) if pattern!='idle' else np.zeros((8,n),dtype=int)
    deck=make(c,variant,bits).replace('PWL(0 0.0)','0')
    w,warn,digest=u.sim(deck)
    start=a.PRE+a.WARM*a.UI
    end=start+len(bits)*a.UI
    vlo=u.PVT[corner][2]
    translated=variant!='control'
    e_lo=[0.,0.]
    if translated:
        e_lo=[-u.integral(w[:,0]*1e12,y*vlo,start,end)/bits.size for y in w[:,8:10].T]
        w=np.delete(w,[8,9],axis=1)
        w[:,13+n:]*=c.core/vlo
    report=a.analyze(c,bits,w,warn,digest)
    metrics=pin_metrics(c,bits,w)
    first,last,fast,slow=[metrics[k] for k in ['first_ps','last_ps','slew_min_ps','slew_max_ps']]
    def check(hi,slew):
        return int(report['pass_screen'] and not metrics['transition_errors'] and
                   bool(metrics['toggles']) and first is not None and first>=270 and
                   last<=hi and fast>=5 and slow<=slew)
    r=dict(corner=corner,variant=variant,pattern=pattern,lanes=n,load_fF=load,
           step_ps=step,raw_bits=bits.size,**metrics,
           **{k:report[k] for k in ('errors','guard_errors','delayed_errors','margin_mV',
                'setup_ps','hold_ps','pass_screen',*(r+'_fJ' for r in a.RAILS))},
           tx_lo_fJ=e_lo[0],rx_lo_fJ=e_lo[1],total_fJ=report['total_fJ']+sum(e_lo),
           nominal_ok=check(430,50),wide_ok=check(500,100),warnings=warn,sha256=digest)
    print(*(r[k] for k in ['corner','variant','pattern','lanes','load_fF','step_ps','pass_screen',
          'first_ps','last_ps','slew_max_ps','total_fJ','wide_ok']),flush=True)
    return r

def cases():
    for variant in ('control','strong','boost','fast','assist','plain'):
        for tag in ('tt','ss'):
            yield tag,variant,'random',2,10,3

if __name__=='__main__':
    a.base.fetch(u.CACHE)
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(one,cases()))
    u.save(HERE/'channel.csv',rows)
