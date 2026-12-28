"""Rebuild whole-reply time and input energy by physical event, independently of deltas."""
from functools import lru_cache
import numpy as np
from compare import HERE,CASES,block,pick,ETA,save
from price_handoff import tx,rx,gate
from system_cost import hop,fold,packer,TT
from gate import sleep
from margins import REFERENCE_ROM,profile
NET=HERE.parent/'reduction'
RAM=HERE.parent/'activation/storage'

@lru_cache(maxsize=3)
def sequences(p,seed=5443):
    """Per-reply visits to the target and the skipped draft position, in token order."""
    p,p2=p if isinstance(p,tuple) else (p,p)
    assert 0<=p<=1 and 0<=p2<=1
    rng=np.random.default_rng(seed)
    at=np.zeros(4096,int)
    difficult=rng.random(4096)<.2
    delta=min(.4,p,4*(1-p))
    pending=np.zeros(4096,bool)
    used=np.zeros((2,4096,512),bool)
    for _ in range(512):
        j=np.where(at<512)[0]
        if len(j)==0:break
        used[0,j,at[j]]=True
        used[1,j,at[j]]=pending[j]
        first,second,state=rng.random((3,len(j)))
        ok=first<(p+np.where(difficult[j],-delta,delta/4))
        pending[j]=ok&(second<p2)
        at[j]+=1+ok.astype(int)+pending[j].astype(int)
        difficult[j]=state<np.where(difficult[j],.9,.025)
    assert at.min()>=512 and at.max()<=514
    return used

def scalar(row,key='total_mW'):
    return float(row[key])

@lru_cache(None)
def workload(m,g,p,kv_bits=16.,kv_passes=1,draft_policy='serial'):
    """Dense target, two proposals plus a bonus, with an optional pending draft step."""
    L,D={8:(32,4096),14:(48,5120)}[m]
    used,due=sequences(p)
    n=used.sum(axis=1)
    def total(v,events=used):
        return np.einsum('ij,j->i',events,v)
    context=2048.+np.arange(512)
    # Same query set and KV concurrency as the earlier reply experiment.
    kv=2*L*1024*kv_bits*(kv_passes*context+3)*1e-9
    att=2*D*L*(3*context+6)*1e-9
    rate=min(3584,g*9*4096/(137*6)*.70)
    attention=total(1000*np.maximum(kv/2048,4*att/rate))
    # 100M parameter draft model, 8 layers and 256 KV channels per layer.
    ops=.2+2*8*768*(2*context+3)*1e-9
    bits=.85+2*8*256*16*(2*context+3)*1e-9
    draft=total(.04+1000*np.maximum(bits/1024,ops/512))
    draft_fee=total(.04+bits*.5+ops*.2)
    missed=.1+2*8*768*context*1e-9
    saved=.425+2*8*256*16*context*1e-9
    if draft_policy=='serial':
        draft+=total(.02+1000*np.maximum(saved/1024,missed/512),due)
        draft_fee+=total(.02+saved*.5+missed*.2,due)
    elif draft_policy=='fused':
        base=.1+2*8*768*(context+1)*1e-9
        mem=(.425+2*8*256*16*(context+1)*1e-9)/1024
        draft+=total(1000*(np.maximum(mem,(missed+base)/512)-np.maximum(mem,base/512)),due)
        draft_fee+=total(.2*missed,due)
    else:
        raise ValueError(draft_policy)
    return n,attention,draft,total(kv),total(att),draft_fee

def account(m,g,mode='random',clocks='on',p=.85,kv_bits=16.,kv_passes=1,draft_policy='serial',
            kind='wide',return_trials=False):
    """All components in rail mJ until final division by input conversion efficiency."""
    n,att_ms,draft_ms,kv,att,draft_fee=workload(m,g,p,kv_bits,kv_passes,draft_policy)
    goal=mode=='goal'
    assert (not goal or clocks=='on') and clocks in ('on','shared','private')
    L={8:32,14:48}[m]
    keys=dict(model_B=m,groups=g,layout='original' if g==72 else 'ordered',direction=-1 if g==72 else 1,
              period=196,latency=1,offset=196,banked=1)
    r=pick(NET/'passes.csv',**keys)
    b=pick(NET/'banks/summary.csv',**keys)
    act=pick(RAM/'ownership/budget.csv',model_B=m,groups=g,corner=TT,mode='ring')
    trios=int(r['trios'])
    words=trios*3*g
    stored=words*2193*8e-9
    raw=words*138*128e-9
    macs=words*4096*3e-9
    vector=int(act['fill_cycles'])*128e-9
    fill=n*int(act['fill_cycles'])*6e-6
    busy=n*trios*196*6e-6
    gaps=att_ms+draft_ms
    other=n*((4*L+1)*(.002+12e-6)+.05+int(r['tail_cycles'])*6e-6+(0 if goal else (L+1)*8e-6))
    t=fill+busy+gaps+other
    # Common input, ROM retention, source and multicast, draft and attention.
    parts=dict(common=t*.10,retention=t*stored/8*5/1024,
               ROM=n*stored*(.07 if goal else REFERENCE_ROM),KV=kv*.5,attention=att*.8,
               draft=draft_fee,broadcast=n*(.05+vector*(.5+.1*g)))
    def fleet(mW,window=t):return window*g*.001*mW
    if goal:
        parts.update(group_idle=fleet(1.6),raw=n*raw*.080,local=n*macs*.20)
    else:
        a=profile(mode)
        qtx,qrx=tx('quiet'),rx('quiet',100)
        low,_,saving=sleep()
        idle=a['analog_idle_mW']+a['strobe_mW']+1.2
        off=.45+low+1.2-saving
        endpoint=(scalar(qtx)+scalar(qrx))
        running=scalar(tx(mode))+scalar(rx(mode,100))
        park=scalar(qtx,'leakage_mW')+scalar(qrx,'leakage_mW')
        parts['wire']=n*raw*a['data_pJ']+fleet(idle,t-gaps)+fleet(off,gaps)
        parts['framing']=fleet(running,busy)+fleet(endpoint,t-gaps-busy)+fleet(park,gaps)
        stop=0*t if clocks=='on' else fill+gaps
        mac_off=0*t if clocks=='on' else fill if clocks=='shared' else stop
        def floor(row,k=1,stopped=stop,leak='leakage_mW'):
            return k*(fleet(scalar(row),t-stopped)+fleet(scalar(row,leak),stopped))
        parts['bridge']=floor(gate('quiet'))+fleet(scalar(gate(mode))-scalar(gate('quiet')),busy)
        parts['math_idle']=floor(block(kind,'quiet'),9,mac_off)
        parts['math_dynamic']=n*macs*scalar(block(kind,mode),'increment_pJ_MAC')
        parts['fold']=floor(fold('quiet'),9)+n*macs*scalar(fold(mode),'incremental_pJ_MAC')
        parts['packing']=floor(packer('quiet'),leak='leak_mW')+n*trios*g*scalar(packer('random'),'increment_pJ')*1e-9
    # SRAM read, write and clock costs are separate from the 56 fF Q load.
    mem=pick(RAM/'views.csv',macro='256x128',corner=TT)
    cap=pick(RAM/'controller/limits/limits.csv',corner=TT,clk_slew_ps=100,input_slew_ps=100,q_load_fF=20)
    ram_W=(scalar(mem,'enabled_uW')+scalar(cap,'clk_fF')*1.2**2/6)*1e-6
    rd=scalar(mem,'read_pJ')
    wr=scalar(mem,'write_pJ')
    q=128*.25*.056*1.2**2
    def ctl(name):return pick(RAM/'issued/power.csv',corner='tt',build='early',pattern=name)
    activity=[ctl(x+str(m)) for x in ('rotate','repeat')]
    unit=max(scalar(v,'incremental_pJ_bit') for v in activity)
    rises=max(int(v['rising_Q']) for v in activity)/49152
    ctl_pJ=128*(unit+rises*.056*1.2**2)
    reads=trios*g*96
    assert reads==int(act['reads'])
    parts['activation']=t*ram_W*int(act['macros'])+fleet(scalar(ctl('quiet')))+n*1e-9*(
        reads*(rd+ctl_pJ)+int(r['fill_writes'])*(wr+q))
    parts['buffers']=t*ram_W*int(b['macros'])+n*1e-9*int(b['reads'])*(rd+wr+2*q)
    parts['ring']=fleet(scalar(hop('quiet',200)))+n*1e-9*(
        int(r['source_scalars'])*scalar(hop('inject',200),'increment_pJ')+
        int(r['merged_scalars'])*scalar(hop('merge',200),'increment_pJ'))
    rail=sum(parts.values())
    if return_trials:return t,rail,n,parts
    rec=dict(model_B=m,groups=g,mode=mode,engine='goal' if goal else kind,clocks=clocks,p=p,
             kv_bits=kv_bits,kv_passes=kv_passes,draft_policy=draft_policy,
             passes=n.mean(),tokens_per_pass=512/n.mean(),tps=512000/t.mean(),
             p05_tps=np.quantile(512000/t,.05),input_W=rail.sum()/(ETA*t.sum()),
             mJ_token=rail.mean()/ETA/512,both100=int(((t<=5120)&(rail<t*ETA)).sum()),
             both150=int(((t<=512000/150)&(rail<t*ETA)).sum()),deadline150=int((t<=512000/150).sum()))
    for tag,time in [('busy',busy),('fill',fill),('other',other),('gaps',gaps)]:
        rec[tag+'_ms_per_pass']=time.sum()/n.sum()
    for key in ('common','retention','ROM','wire','framing','bridge','math_idle','math_dynamic','fold',
                'packing','group_idle','raw','local','activation','buffers','ring','broadcast','KV','attention','draft'):
        rec[key+'_mW']=np.sum(parts.get(key,0))*1000/(ETA*t.sum())
    return rec

def ledger():
    for m,g in CASES:
        for mode in ('quantized','random','goal'):
            for clocks in (('on',) if mode=='goal' else ('on','shared','private')):
                yield account(m,g,mode,clocks)

def stress():
    for p in (.3,.5,.7,.8,.85,.90,.95,1.):
        for m,g in CASES:
            for opts in ({},dict(kv_passes=3),dict(kv_bits=9.),dict(draft_policy='fused'),
                         dict(kv_bits=9.,draft_policy='fused')):
                for mode in ('goal','random'):
                    yield account(m,g,mode,p=p,**opts)

if __name__=='__main__':
    save(HERE/'ledger.csv',list(ledger()))
    save(HERE/'sensitivity.csv',list(stress()))
