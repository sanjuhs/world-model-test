"""Small ICsprout55 interface experiments. No PDK device models are bundled."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv,hashlib,os,re,subprocess,sys,tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'analog'))
import array32 as a
from handoff import crossings

CACHE=Path(os.environ.get('MODELS','/tmp/hwm-analog'))
INV=a.CELLS.read_text().split('* Parallel')[0]
PVT={'tt':('tt',1.2,.70,27),'ss':('ss',1.08,.63,125),'ff':('ff',1.32,.77,0),
     'snfp':('snfp',1.32,.63,125),'fnsp':('fnsp',1.08,.63,125),
     'ss_cold':('ss',1.32,.63,0),'tt_low':('tt',1.2,.63,27)}
UP=['direct','basic','stack','keeper','wide']
DOWN=['plain','chain','assist','strong','boost','fast']
def up(variant):
    # Replace first mux inverter with the inverting side of a differential shifter.
    # Series pFET driven by input weakens keeper during initial pull down.
    if variant in ('reference','direct'):
        return '.subckt up d b h l\nXi d out h inv\nXj out b h inv mult=2\n.ends'
    n,p,extra={'basic':(4,360,False),'stack':(3,360,True),
               'keeper':(4,720,True),'wide':(6,720,True)}[variant]
    s=['.subckt up d b h l','Xi d db l inv mult=2']
    for y,yb,x in [('out','op','d'),('op','out','db')]:
        s.append(f'Xn{y} {y} {x} 0 0 nm1p2_svt_lp w=360n l=60n mr={n}')
        node=('m'+y) if extra else 'h'
        if extra:
            s.append(f'Xa{y} {node} {x} h h pm1p2_svt_lp w={p}n l=60n')
        s.append(f'Xp{y} {y} {yb} {node} h pm1p2_svt_lp w={p}n l=60n')
    return '\n'.join(s+['Xj out b h inv mult=2','.ends'])

def down(variant):
    # Replace original output inverter from active-low held value hb.
    # All components are 55 nm. No 1.2 V node drives an ASAP7 transistor.
    ref='.subckt down hb q h l\n'
    if variant=='reference':
        return ref+'Xi hb q h inv mult=2\n.ends'
    if variant=='plain':
        return ref+'Xi hb q l inv mult=4\n.ends'
    sizes={'chain':(2,4,1,0),'assist':(2,4,1,3),'strong':(4,8,2,6),'boost':(5,11,3,9),'fast':(6,14,4,12)}
    if variant in sizes:
        m,p,n,k=sizes[variant]
    else:
        m,p,n,k=map(int,variant.split('_'))
    lines=[f'X1 hb a h inv mult={m}',f'X2 a b h inv mult={m}',
           f'Xn q b 0 0 nm1p2_svt_lp w=360n l=60n mr={n}',
           f'Xp q b l l pm1p2_svt_lp w=720n l=60n mr={p}']
    if k:
        lines.append(f'Xa l a q 0 nm1p2_svt_lp w=360n l=60n mr={k}')
    return ref+'\n'.join(lines)+'\n.ends'

def preamble(tag):
    c,hi,lo,T=PVT[tag]
    return f"""* Mixed-supply logic interface
.lib '{a.base.LIB}' {c}_mos_pre
.temp {T}
.options reltol=0.001 abstol=0.1p vntol=1u method=trap
{INV}
Vh h 0 {hi}
Vl l 0 {lo}
"""
def finish(signals,step=2,end=14500):
    return f"""
.control
set wr_singlescale
set numdgt=12
save {signals}
tran {step}p {end}p 0 {step}p
wrdata wave.dat {signals}
quit
.endc
.end
"""

def sim(deck,dc=False):
    with tempfile.TemporaryDirectory(prefix='boundary-') as t:
        path=Path(t)
        a.base.prepare(CACHE,path)
        (path/'test.sp').write_text(deck)
        r=subprocess.run(['ngspice','-b','test.sp'],cwd=t,stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT,text=True,timeout=1200)
        if r.returncode or 'aborted' in r.stdout.lower() or not (path/'wave.dat').is_file():
            raise RuntimeError(r.stdout[-1500:])
        w=np.loadtxt(path/'wave.dat')
        assert np.all(np.isfinite(w)) and np.all(np.diff(w[:,0])>0)
        warnings=' | '.join(sorted(set(re.findall(r'Warning:.*',r.stdout))))[:250]
        result=w,warnings,hashlib.sha256(deck.encode()).hexdigest()
        return (*result,np.loadtxt(path/'op.dat')) if dc else result

def integral(t,y,left,right):
    """V*A*ps integrated to fJ, A*ps to fC."""
    keep=(t>left)&(t<right)
    trap=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
    return 1000*trap(np.r_[np.interp(left,t,y),y[keep],np.interp(right,t,y)],np.r_[left,t[keep],right])

def evaluate(args):
    direction,variant,tag,load,slew,step=args
    c,high,low,T=PVT[tag]
    upshift=direction=='up'
    vi=low if upshift and variant!='reference' else high
    vo=high if upshift or variant=='reference' else low
    edge=slew/.8
    inputs=f'Vi d 0 PULSE(0 {vi} {1000-edge/2}p {edge}p {edge}p {2000-edge}p 4000p)'
    deck=preamble(tag)+(up(variant) if upshift else down(variant))
    deck+=f'\n{inputs}\nXcell d q h l {direction}\nCL q 0 {load}f\n'
    deck+=finish('v(d) v(q) i(vi) i(vh) i(vl)',step)
    deck=deck.replace('quit',f'dc Vi 0 {vi} {vi}\nwrdata op.dat v(q) i(vh) i(vl)\nquit')
    w,warn,sha,op=sim(deck,True)
    t,d,q,s,h,l=w.T
    t=t*1e12
    assert t[-1]>=14400
    q=q/vo
    if not upshift:
        q=1-q
    C=[]
    for t0 in (5000,7000,9000,11000):
        C.append(abs(integral(t,s,t0-500,t0+1500))/vi)
    errors=0
    delays=[]
    slews=[]
    good=[]
    for i,t0 in enumerate((5000,7000,9000,11000)):
        window=(t>t0-500)&(t<t0+1500)
        edges=[crossings(t[window],q[window],v) for v in (.1,.5,.9)]
        state=np.interp(t0+1400,t,q)
        if i%2: state=1-state
        if any(len(x)!=1 for x in edges) or state<.9:
            errors+=1
        else:
            v10,v50,v90=[v[0] for v in edges]
            delays.append(v50-t0)
            slews.append(abs(v90-v10))
            good.append(max(v90,v10)-t0)
    E=[-integral(t,y*v,4500,12500)/4 for y,v in [(h,high),(l,low)]]
    assert op.shape==(2,4)
    static=-1e9*(op[:,2]*high+op[:,3]*low)
    return dict(direction=direction,variant=variant,pvt=tag,hi_V=high,lo_V=low,temp_C=T,
                output_fF=load,input_slew_ps=slew,step_ps=step,errors=errors,
                min_delay_ps=min(delays,default=None),max_delay_ps=max(delays,default=None),
                max_slew_ps=max(slews,default=None),valid_ps=max(good,default=None),
                overshoot_mV=1000*vo*max(q.max()-1,-q.min()),input_max_fF=max(C),hi_fJ_edge=E[0],lo_fJ_edge=E[1],total_fJ_edge=sum(E),
                static_d0_nW=static[0],static_d1_nW=static[1],warnings=warn,sha256=sha)

def save(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:f'{v:.10g}' if isinstance(v,float) else v for k,v in row.items()})

def cases():
    for p in PVT:
        for v in ['reference']+UP:
            yield 'up',v,p,4,20 if v=='reference' else 80,2
        for v in ['reference']+DOWN:
            yield 'down',v,p,10,30,2

if __name__=='__main__':
    a.base.fetch(CACHE)
    with ThreadPoolExecutor(4) as pool:
        results=list(pool.map(evaluate,cases()))
    save(HERE/'cells.csv',results)
