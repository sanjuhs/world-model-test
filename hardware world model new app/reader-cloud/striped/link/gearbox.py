"""Feed the 55 nm serializer directly from the 55 nm g15/g30 four-bit gearbox."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
BOUNDARY=HERE.parents[1]/'translation'
sys.path.insert(0,str(BOUNDARY))
import channel
from cells import a,CACHE,sim,integral,save,down
from budget import read,only
from encoded import phases

# G15/G30 output arrival floor/ceiling and reported slew ceiling in ps, rounded
# outward per phase from the OpenROAD 5 fF report. See README for derating.
LIMITS={'tt':[(224,266,91),(231,270,104),(229,273,105),(234,272,110)],
        'ss':[(397,460,153),(410,466,173),(407,472,175),(414,470,183)]}

def source(c,bits):
    d=a.deck(c,bits)
    low=.70 if c.corner=='tt' else .63
    d=d.replace('.subckt sense pad ref ck q v','.subckt sense pad ref ck q v l')
    d=d.replace('Xbuf hb q v inv mult=2','Xbuf hb q v l down')
    d=d.replace(' rx_core sense',' rx_core rx_lo sense')
    d=d.replace('.subckt hold',f'Vrx_lo rx_lo 0 {low}\n'+down('boost')+'\n.subckt hold')
    d=d.replace('i(vrefbias) v(ref)','i(vrefbias) i(vrx_lo) v(ref)')
    edges=a.PRE+np.arange(0,len(bits)+16,4)*a.UI
    seq=bits[np.arange(-a.WARM,len(bits)+8)%len(bits)]
    drivers=[]
    for j in range(c.lanes):
        for p in range(4):
            lo,hi,top=LIMITS[c.corner][p]
            z=f'{p}_{j}'
            cq=lo+(hi-lo)*((13*j+3*p)%c.lanes)/(c.lanes-1)
            factor=(.5 if (j//2+p)%2==0 else 1.)
            rise=top*factor/.4
            wave=[f'Vd{z} d{z} 0 PWL(0 0']
            old=0
            for v,t in zip(seq[p::4,j],edges-c.select_ps+cq,strict=True):
                if v!=old:
                    wave.append(f'+ {t-rise/2:.3f}p {old*c.core} {t+rise/2:.3f}p {v*c.core}')
                    old=v
            src='\n'.join(wave)+')' if len(wave)>1 else f'Vd{z} d{z} 0 0'
            begin,end=d.index(f'Vd{z} d{z} 0 PWL'),d.index(f'Xi{z} d{z} x{z} tx_mux inv')
            d=d[:begin]+src+'\n'+d[end:]
            drivers.append((z,j,p,cq,factor))
    key=f'v(q3_{c.lanes-1})'
    assert d.count(key)==2
    d=d.replace(key,key+' '+' '.join('i(vd'+z+')' for z,*_ in drivers))
    return d,drivers

def run(job):
    tag,pattern=job
    r=only(BOUNDARY/'encoded.csv',corner=tag,pattern=pattern)
    c=replace(channel.params(tag),pattern=pattern,nbytes=2)
    bits=phases([int(r[f'word{k}_hex'],16) for k in range(4)])
    deck,drivers=source(c,bits)
    w,warn,sha=sim(deck)
    vi=c.core
    vlo=.70 if tag=='tt' else .63
    assert w.shape[1]==13+5*c.lanes+1+4*c.lanes
    t=w[:,0]*1e12
    start=a.PRE+a.UI*a.WARM
    end=start+len(bits)*a.UI
    elo=-integral(t,w[:,8]*vlo,start,end)/bits.size
    charge=[]
    for driver,y in zip(drivers,w[:,-len(drivers):].T,strict=True):
        z,lane,phase,cq,factor=driver
        for idx in range(phase,len(bits),4):
            change=int(bits[idx,lane]) - int(bits[idx-4,lane])
            if not change:
                continue
            tc=start+2000*(idx//4)-c.select_ps+cq
            q=-integral(t,y,tc-1000,tc+1000)
            charge.append(dict(corner=tag,pattern=pattern,lane=lane,phase=phase,
                 cycle=idx//4,change=change,launch_ps=cq,derate=factor,
                 slew_30_70_ps=LIMITS[tag][phase][2]*factor,input_fC=q,effective_fF=q*change/vi))
    w=np.delete(w[:,:-len(drivers)],8,axis=1)
    w[:,13+c.lanes:]*=vi/vlo
    data=a.analyze(c,bits,w,warn,sha)
    metrics=channel.pin_metrics(c,bits,w)
    assert len(charge)==int(r['toggles'])==metrics['toggles']
    valid=int(data['pass_screen'] and not metrics['transition_errors'] and
              270<=metrics['first_ps']<=metrics['last_ps']<=500 and
              5<=metrics['slew_min_ps']<=metrics['slew_max_ps']<=100)
    costs=[x['effective_fF'] for x in charge]
    gross=elo+data['total_fJ']
    delta=gross-float(r['total_fJ'])
    out=dict(corner=tag,pattern=pattern,raw_bits=bits.size,**metrics,
             **{k:data[k] for k in ('errors','guard_errors','delayed_errors','margin_mV',
               'setup_ps','hold_ps','pass_screen',*(x+'_fJ' for x in a.RAILS))},
             rx_lo_fJ=elo,total_fJ=gross,wide_ok=valid,translated_fJ=r['total_fJ'],delta_fJ=delta,
             group_delta_mW=.064*delta,min_input_fF=min(costs),max_input_fF=max(costs),
             warnings=warn,sha256=sha)
    print(tag,pattern,valid,gross,delta,max(costs),data['margin_mV'],metrics['last_ps'],flush=True)
    return out,charge

if __name__=='__main__':
    a.base.fetch(CACHE)
    jobs=[(tag,pattern) for tag in ('tt','ss') for pattern in ('random','quantized')]
    with ThreadPoolExecutor(4) as pool:
        results=list(pool.map(run,jobs))
    save(HERE/'channel.csv',[row for row,_ in results])
    save(HERE/'charge.csv',[q for _,items in results for q in items])
