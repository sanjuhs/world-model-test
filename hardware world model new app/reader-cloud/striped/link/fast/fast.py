"""Replay actual FF launch envelope, nominal and early sample strobes, then vary the digital capture point."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from math import floor,ceil
import sys
import numpy as np

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import gearbox as g
from gearbox import a,channel,CACHE,sim,save,only,read,phases,integral,BOUNDARY


class Fast(a.Job):
    @property
    def core(self):
        return 1.32

    @property
    def temp(self):
        return 0


def bounds():
    for phase in range(4):
        r=only(D.parents[1]/'gear/ports.csv',build='g15',load_fF=5,corner='ff',port=f'tx_data[{phase}]')
        first,last,slew=(float(r[k])*1000 for k in ('early_ns','late_ns','slew_max_ns'))
        yield dict(phase=phase,first_ps=first,last_ps=last,slew_max_ps=slew,
                   lo=floor(first),hi=ceil(last),s=ceil(slew))

g.LIMITS['ff']=[(r['lo'],r['hi'],r['s']) for r in bounds()]

def prepare(pattern,sample):
    c=Fast(name='fast',corner='ff',pattern=pattern,nbytes=2,sample_ps=sample,capture_ps=400)
    ref=only(BOUNDARY/'encoded.csv',corner='tt',pattern=pattern)
    bits=phases([int(ref[f'word{k}_hex'],16) for k in range(4)])
    deck,drivers=g.source(c,bits)
    assert deck.count('Vrx_lo rx_lo 0 0.63')==1
    deck=deck.replace('Vrx_lo rx_lo 0 0.63','Vrx_lo rx_lo 0 0.77')
    assert 'ff_mos_pre' in deck and '.temp 0\n' in deck
    for rail in ('rx_core','rx_clk','tx_mux','tx_core','tx_clk'):
        assert f'V{rail} {rail} 0 1.32' in deck
    return c,bits,deck,drivers

def run(job):
    pattern,sample=job
    c,bits,deck,drivers=prepare(*job)
    w,warn,sha=sim(deck)
    assert w.shape[1]==302
    t=w[:,0]*1e12
    start=a.PRE+a.WARM*a.UI
    end=start+len(bits)*a.UI
    lo=-integral(t,w[:,8]*.77,start,end)/bits.size
    caps=[]
    for (_,lane,phase,cq,_),y in zip(drivers,w[:,-len(drivers):].T,strict=True):
        for idx in range(phase,len(bits),4):
            change=int(bits[idx,lane])-int(bits[idx-4,lane])
            if change:
                tc=start+2000*(idx//4)-c.select_ps+cq
                caps.append(-integral(t,y,tc-1000,tc+1000)*change/c.core)
    w=np.delete(w[:,:-len(drivers)],8,axis=1)
    w[:,13+c.lanes:]*=c.core/.77
    rows=[]
    for capture in (400,380,360,340,320,300,280,260,240):
        f=replace(c,capture_ps=capture)
        data=a.analyze(f,bits,w,warn,sha)
        m=channel.pin_metrics(f,bits,w)
        first,last=m['first_ps'],m['last_ps']
        assert m['toggles']==len(caps)
        def valid(latest,slew):
            return int(data['pass_screen'] and not m['transition_errors'] and
                       270<=first<=last<=latest and 5<=m['slew_min_ps']<=m['slew_max_ps']<=slew)
        r=dict(pattern=pattern,sample_ps=sample,capture_ps=capture,raw_bits=bits.size,**m,
               **{k:data[k] for k in ('errors','guard_errors','delayed_errors','margin_mV',
                 'setup_ps','hold_ps','pass_screen',*(x+'_fJ' for x in a.RAILS))},
               rx_lo_fJ=lo,total_fJ=lo+data['total_fJ'],max_input_fF=max(caps),
               early_slack_ps=first-270,late_slack_ps=500-last,nominal_ok=valid(430,50),
               wide_ok=valid(500,100),warnings=warn,sha256=sha)
        rows.append(r)
    save(D/f'{pattern}_{sample}.csv',rows)
    print(pattern,sample,first-160,last-160,r['margin_mV'],r['total_fJ'],
          [x['capture_ps'] for x in rows if x['wide_ok']],flush=True)

if __name__=='__main__':
    a.base.fetch(CACHE)
    save(D/'launch.csv',list(bounds()))
    jobs=[(mode,sample) for sample in (475,385) for mode in ('random','quantized')]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run,jobs))
