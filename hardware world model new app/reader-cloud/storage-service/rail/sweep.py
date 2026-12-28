"""Run single-threaded from any folder. Scratch checkpoints remain outside the study."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from rail import Run,SRC,base,deck,run
from schedule import save


def cases():
    for network in ('low','standard'):
        for policy in ('local4','serial'):
            yield Run(policy=policy,network=network)
    for policy in ('local4','serial'):
        yield Run(policy=policy,pulse_ns=.75)
    yield Run(policy='quiet',network='standard')
    yield Run(policy='quiet')
    yield Run(policy='sync')
    yield Run(policy='serial',network='cap')
    for policy in ('local4','serial'):
        yield Run(policy=policy,voltage=1.2,charge=1,network='standard')
    yield Run(policy='serial',step_ps=4)
    yield Run(policy='local4',step_ps=4)


def runner(settings,models,work,save_csv=True):
    base.fetch(models)
    work.mkdir(exist_ok=True,parents=True)
    print('Scratch',work,flush=True)
    rows=[]
    traces=[]
    for case in settings:
        key=hashlib.sha256(deck(case).encode()).hexdigest()
        ckpt=work/(key+'.json')
        if not ckpt.exists():
            r,t=run(case,models)
            ckpt.write_text(json.dumps([r,t]))
        r,t=json.loads(ckpt.read_text())
        assert r['sha256']==key
        print(r['policy'],r['network'],r['charge'],r['pulse_ns'],r['step_ps'],
              round(r['margin_mV'],3),'mV',round(r['overlap_min_V'],6),'V',flush=True)
        rows.append(r)
        traces.extend(dict(id=key[:12],**p) for p in t)
    if save_csv:
        save(SRC/'results.csv',rows)
        save(SRC/'trace.csv',traces)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,default=Path('/tmp/hwm-analog'))
    p.add_argument('--work',type=Path)
    args=p.parse_args()
    runner(cases(),args.models,args.work or Path(tempfile.mkdtemp(prefix='sixbank.')))
