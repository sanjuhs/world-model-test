"""Connect all G registered, 65-bit one-way ring nodes for a projection."""
from concurrent.futures import ThreadPoolExecutor
import tempfile,subprocess
from schedule import *
import replay

def chain(job):
    m,g,R,C,P,guard=job
    plan=arrange('ordered',R,C,g)
    paths=assign(R,C,g,plan,1)
    log=list(calendar(paths,g,R,len(plan[0]),P,guard))
    slots,commands=replay.calendar(log,C//512,g)
    info,_=projection(R,C,g,'ordered',1,P,guard)
    cycles=max(e for *_,e in log)
    assert cycles==info['cycles_budget']+info['useful_tail_cycles']
    assert R%8==0
    with tempfile.TemporaryDirectory() as work:
        with (Path(work)/'schedule.txt').open('w') as f:
            print(cycles,file=f)
            for line in commands:print(*line,file=f)
        args=[f'-Preplay.{k}={v}' for k,v in dict(G=g,DIR=1,R=R,Q=C//512,SLOTS=slots).items()]
        subprocess.run(['iverilog','-g2012','-s','replay',*args,'-o','sim',
            src.parent/'reduction/replay.sv',src.parent/'reduction/hop/hop.v'],cwd=work,check=True)
        result=subprocess.check_output(['vvp','sim'],cwd=work,text=True,timeout=240)
    expect=','.join(map(str,['PASS',g,1,R,C//512,cycles,3*R,info['merged_scalars'],info['buffered_scalars']]))
    assert result.splitlines()[0]==expect,result
    return dict(model_B=m,groups=g,rows=R,cols=C,period=P,guard=guard,cycles=cycles,
        scalars_checked=3*R,merges=info['merged_scalars'],incoming_reads=info['buffered_scalars'],
        local_spill_words=info['spill_scalars'],result='PASS')

if __name__=='__main__':
    cases=[(8,56,4096,14336,138,32),(8,56,6144,4096,138,32),
           (8,56,4096,14336,138,40),(8,56,4096,14336,150,40),
           (8,72,4096,14336,138,32),(14,96,5120,13824,138,32)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        save('chain',list(pool.map(chain,cases)))
