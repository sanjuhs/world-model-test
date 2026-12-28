"""Compare observed primary-output toggles against the slope of OpenSTA switching power."""
from pathlib import Path
import sys
from cluster import HERE,pick,save,scalar
LOADS={'stream':(5,10),'packer':(50,100),'fold':(50,100),'bridge':(50,100)}
PORTS=dict(stream=dict(x_take=1,fault=1,out_valid=1,out_value=29,out_exp=5,commit=1),
           packer=dict(out_word=65,out_valid=1,out_last=1,fault=1,busy=1),
           fold=dict(out_valid=1,out_value=60),bridge=dict(staged=384,valid=3,start=3,abort=1))

def flips(path,top):
    lookup={}
    with path.open('rb') as f:
        depth=0
        for ln in f:
            if ln.startswith(b'$enddefinitions'):break
            if ln.startswith(b'$scope'):depth+=1
            if ln.startswith(b'$upscope'):depth-=1
            if depth==2 and ln.startswith(b'$var'):
                info=ln.split()
                name=info[4].decode()
                if name in PORTS[top]:
                    width=PORTS[top][name]
                    assert int(info[2])>=width
                    lookup[info[3]]=(width,2 if name=='abort' else 1)
        assert len(lookup)==len(PORTS[top]),(top,lookup)
        before={}
        total=0
        for ln in f:
            if ln[:1]==b'b':
                val,key=ln[1:].split()
            elif ln[:1] in (b'1',b'0',b'x',b'z'):
                val,key=ln[:1],ln[1:-1]
            else:continue
            if key not in lookup:continue
            w,factor=lookup[key]
            if b'x' in val or b'z' in val:
                assert key not in before,(top,key)
                continue
            x=int(val,2)&((1<<w)-1)
            total+=factor*(x^before.get(key,x)).bit_count()
            before[key]=x
    return total

def test(root):
    for top,(lo,hi) in LOADS.items():
        for mode in (['random'] if top=='packer' else ['random','quantized']):
            events=flips(root/'routed'/top/(mode+'.vcd'),top)
            for corner,v in [('TT',.7),('SS',.63),('FF',.77)]:
                def read(load):
                    return pick(HERE/'power.csv',top=top,build='routed',corner=corner,
                                load_fF=load,mode=mode,method='vcd_clock')
                a,b=read(lo),read(hi)
                # A toggle costs 1/2 C V^2 on average, fF * V^2 / ns = uW.
                pred=.5*events*(hi-lo)*v**2/scalar(b,'duration_ns')
                actual=(scalar(b,'switching_mW')-scalar(a,'switching_mW'))*1000
                yield dict(top=top,mode=mode,corner=corner,volts=v,lo_fF=lo,hi_fF=hi,weighted_toggles=events,
                           duration_ns=scalar(b,'duration_ns'),predicted_uW=pred,delta_uW=actual,error_nW=1000*(actual-pred))
if __name__=='__main__':save(HERE/'load_check.csv',list(test(Path(sys.argv[1]))))
