"""Continue an eight-layer mixed model on replay or fresh spiral lessons.
Each branch starts from a copy of the v1 final state, including Adam moments.
Validation always covers all four original lessons in full. No test access.
"""
import argparse
from contextlib import nullcontext
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
from unittest.mock import patch

import torch
from . import progression as p
from .tied_lm import TiedLM

OUT=p.RUNS/'phase2'
V2=p.ROOT.parent/'corpus_v2'/'data'
KINDS=('signed','C','tied_B')
SEEDS=(101,202,303)
def sha(f):
    with f.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
def origin(kind,seed):
    return p.RUNS/('mixed_tied64' if kind=='tied_B' else 'mixed64')/f'{kind}_{seed}_s4.pt'
def load(checkpoint):
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    cls=TiedLM if state['kind']=='tied_B' else p.ProgressiveLM
    net=cls(state['kind'],state['width'],state['depth'])
    net.load_state_dict(state['weights'])
    assert torch.all(net.gain==1.) and state['depth']==8
    return net.eval()
def metric(net,batches):
    evaluation=p.evaluate(net,batches)
    last=evaluation['layers'][-1]
    return dict(ppl=last['ppl'],prose_ppl=math.exp(last['prose_ce']),
        accuracy=evaluation['next_token_accuracy'],targets=evaluation['targets'],
        prose=evaluation['prose_targets'],silent=[l['silent'] for l in evaluation['layers']])
def batches(branch,step):
    if branch=='replay':
        data=[b for i in range(1,5) for b in p.dataset(i,'train')]
        random.Random(8730).shuffle(data)
        return data
    # Restrict the alternate paths to dataset reads. V1 remains the fixed validation set.
    with patch.object(p,'DATA',V2):
        return p.dataset(step,'train')
def run(kind,seed,branch,threads):
    torch.set_num_threads(threads)
    parent=origin(kind,seed)
    assert parent.is_file() and parent.with_suffix('.json').is_file()
    out=OUT/branch/f'{kind}_{seed}'
    out.mkdir(exist_ok=True,parents=True)
    lock=(out/'train.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sources=[parent,p.DATA/'manifest.json',p.DATA/'tokenizer.json',Path(__file__),
        p.ROOT/'network.py',p.ROOT/'progression.py',p.ROOT/'tied_lm.py']
    if branch=='fresh':
        sources += [V2/'manifest.json']
        assert sha(V2/'tokenizer.json')==sha(p.DATA/'tokenizer.json')
    record={str(s.relative_to(p.ROOT.parent)):sha(s) for s in sources}
    ident=out/'sources.json'
    if ident.exists():
        assert json.loads(ident.read_text())==record
    else:
        p.write_json(ident,record)
    dest=out/parent.name
    if not dest.exists():
        shutil.copyfile(parent,dest.with_suffix('.tmp'))
        dest.with_suffix('.tmp').replace(dest)
    assert sha(parent)==sha(dest)
    val=[b for i in range(1,5) for b in p.dataset(i,'val')]
    settings=argparse.Namespace(kinds=[kind],seeds=[seed],width=64,fixed_depth=8,
        batch=24,threads=threads,lr=.0015,final_only=False,tag=branch,deadline=None,
        train_manifest=sha((V2 if branch=='fresh' else p.DATA)/'manifest.json'),
        evaluation='all_v1_validation')
    scores=out/'validation.json'
    points={'10M':metric(load(dest),val)}
    print(branch,kind,seed,'Start',points,flush=True)
    n=1 if branch=='replay' else 4
    for step in range(1,n+1):
        stage=step+4
        path=p.checkpoint_path(out,kind,seed,stage)
        data=batches(branch,step)
        expected=(10001748 if branch=='replay' else
            json.loads((V2/'manifest.json').read_text())['parts'][f'train_{step}']['tokens'])
        assert sum(int((y!=p.IGNORE).sum()) for _,y,_ in data)==expected
        trainer=patch.object(p,'ProgressiveLM',TiedLM) if kind=='tied_B' else nullcontext()
        with trainer:
            p.train_one(settings,kind,seed,stage,data,val,out)
        del data
        result=json.loads(path.with_suffix('.json').read_text())
        assert result['targets']==expected and result['depth']==8
        scores_now=metric(load(path.with_suffix('.pt')),val)
        assert abs(scores_now['ppl']-result['validation']['layers'][-1]['ppl'])<1.e-5
        points[f'{10*(step+1)}M']=dict(scores_now,additional_this_block=expected,
            weights_sha256=sha(path.with_suffix('.pt')))
        p.write_json(scores,points)
        print(branch,kind,seed,'Measured',points,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('branch',choices=('replay','fresh'))
    parser.add_argument('kind',choices=KINDS)
    parser.add_argument('seed',type=int,choices=SEEDS)
    parser.add_argument('--threads',type=int,default=2)
    run(**vars(parser.parse_args()))
