"""Intervene on a single subject position in frozen language models. No training."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from curriculum import agreement
from . import progression as p
from .network import rms
from .tied_lm import TiedLM

OUT = p.RUNS / 'agreement'
PLAN = p.ROOT / 'AGREEMENT.md'
PLAN_SHA = '20f36a71d4e0bd94dfb1ffd939273c4cfa801032890278e5106ab24406feaa39'
EXAM = p.RUNS / 'final_exam/results.json'
ARMS = ('signed','A','B','C','tied_signed','tied_B')
SEEDS = (101,202,303)
LAYERS = 8
SUBJECT = 2


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(net):
    h = hashlib.sha256()
    for k,t in sorted(net.state_dict().items()):
        h.update(k.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def group(arm):
    return 'tied64' if arm.startswith('tied_') else 'growing64'


def verify_sources():
    require(digest(PLAN) == PLAN_SHA, 'Study plan changed')
    base = p.ROOT.parent
    files = [PLAN, Path(__file__), Path(agreement.__file__), base/'curriculum/loader.py', EXAM,
             *(p.ROOT / name for name in ('network.py','progression.py','tied_lm.py')),
             *(p.DATA / name for name in ('manifest.json','tokenizer.json')),
             p.RUNS/'tied64/sources.json']
    hashes = {str(f.relative_to(base)):digest(f) for f in files}
    manifest = json.loads((p.DATA/'manifest.json').read_text())
    for name, code in manifest['sha256'].items():
        if name == 'tokenizer.json' or name.startswith('train_'):
            require(digest(p.DATA/name)==code, name)
    for name, code in json.loads((p.RUNS/'tied64/sources.json').read_text()).items():
        path = p.DATA/name if name=='manifest.json' else p.ROOT/name
        require(digest(path)==code, name)
    exam = json.loads(EXAM.read_text())
    expected = {}
    for row in exam['results']:
        kind = row['model']
        if kind not in ARMS or row['group']!=group(kind):
            continue
        key = (kind,row['seed'])
        require(key not in expected, 'Repeated checkpoint')
        file = p.RUNS/row['group']/f"{kind}_{row['seed']}_s4.pt"
        require(digest(file)==row['checkpoint_sha256'], str(file))
        expected[key] = row['checkpoint_sha256']
    require(set(expected)=={(a,s) for a in ARMS for s in SEEDS},'Incomplete cohort')
    return hashes,expected


def model(arm, seed, sha):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        cls = TiedLM if group(arm)=='tied64' else p.ProgressiveLM
        net = cls(arm,64,LAYERS).eval()
    if sha is not None:
        raw=(p.RUNS/group(arm)/f'{arm}_{seed}_s4.pt').read_bytes()
        require(hashlib.sha256(raw).hexdigest()==sha, 'Changed checkpoint')
        obj=torch.load(io.BytesIO(raw), weights_only=True, map_location='cpu')
        require((obj['kind'],obj['seed'],obj['depth'],obj['width'],obj['stage'])
                ==(arm,seed,LAYERS,64,4), 'Wrong checkpoint')
        net.load_state_dict(obj['weights'],strict=True)
    return net


def check_tensor(t, positive):
    require(torch.isfinite(t).all(), 'Non-finite state')
    if positive:
        require(t.min()>=0, 'Negative hidden state or weight')


def patch(state, intervention):
    """Input shape [lemma, suffix, number, token, dimension]."""
    if state.ndim!=5 or state.shape[2]!=2 or state.shape[0]<2:
        raise ValueError('Expected paired state grid')
    edited=state.clone()
    rows=state[...,SUBJECT,:]
    if intervention=='number':
        edited[...,SUBJECT,:]=rows.flip(2)
    elif intervention=='control':
        edited[...,SUBJECT,:]=rows.roll(-1,0)
    elif intervention!='identity':
        raise ValueError('Unknown patch')
    return edited


def readout(net, hidden, choices):
    """Return two raw logits, log normalizer and the two vocabulary ranks."""
    logits=net.logits(hidden.flatten(0,-2))
    check_tensor(logits,net.kind!='signed')
    selected=logits[:,list(choices)]
    ranks=torch.stack([(logits>v[:,None]).sum(-1)+1 for v in selected.T],dim=-1)
    values=torch.cat([selected,torch.logsumexp(logits,dim=-1,keepdim=True),ranks],dim=-1)
    return values.view(*hidden.shape[:-1],5)


def close(t, ref, label):
    err=float((t-ref).abs().max())
    require(err<2.e-4,label+' error '+str(err))
    return err


@torch.inference_mode()
def assay(net, prompts, choices, interventions):
    n,s,k,length=prompts.shape
    require(not net.training and all(not b.training for b in net.layers)
            and torch.all(net.gain==1) and net.temperature>0,'Training mode or inactive layer')
    before=fingerprint(net)
    positive=net.kind!='signed'
    for val in net.parameters():
        check_tensor(val,positive)
    ids=prompts.flatten(0,2)
    layers, traces=net.encode(ids)
    del traces
    clean=readout(net,layers[-1][:,-1].view(n,s,k,-1),choices)
    bare=readout(net,layers[-1][:,SUBJECT].view(n,s,k,-1),choices)
    short=net(prompts[:,0,:,:SUBJECT+1].reshape(n*k,-1))[:,-1,list(choices)]
    errors=[close(bare[...,:2],short.view(n,1,k,2),'Bare vs suffixed')]
    states=[rms(net.embedding[ids]),*layers]
    trials=[]
    for depth, full in enumerate(states):
        check_tensor(full,positive)
        x=full.view(n,s,k,length,-1)
        errors.append(close(x[:,:,:1,:SUBJECT],x[:,:,1:,:SUBJECT],'Prefix changed'))
        if not interventions:
            continue
        vals=[]
        for edit in ('identity','number','control'):
            y=patch(x,edit).flatten(0,2)
            for block in list(net.layers)[depth:]:
                y=block(y)[0]
                check_tensor(y,positive)
            final=y.view(n,s,k,length,-1)
            errors.append(close(final[...,SUBJECT,:],patch(states[-1].view_as(x), edit)[...,SUBJECT,:],
                                'Bare patch changed'))
            if edit=='identity':
                errors.append(close(y,states[-1],'Identity replay'))
                continue
            if depth==0:
                donor=states[-1].view_as(x)
                donor=donor.flip(2) if edit=='number' else donor.roll(-1,0)
                errors.append(close(final,donor,'Input replacement'))
            # Independent readout at the final position after replay.
            scores=net.logits(y[:,-1])[:,list(choices)].view(n,s,k,2)
            check_tensor(scores,positive)
            if depth==len(net.layers):
                errors.append(close(scores,clean[...,:2],'Late replacement'))
            vals.append(scores)
        trials.append(torch.stack(vals))
    require(before==fingerprint(net),'Model changed')
    return clean.numpy(),bare[:,0].numpy(),(torch.stack(trials).numpy() if trials else None),max(errors)


def study():
    sources,checks=verify_sources()
    inputs,nouns,suffixes,choices,counts=agreement.build()
    ids=torch.as_tensor(inputs,dtype=torch.long)
    n,s,k,t=ids.shape
    require(k==2 and t>3 and s%2==0 and (n,s)==(len(nouns),len(suffixes)),'Bad prompts')
    require((ids[:,:,0]!=ids[:,:,1]).sum()==n*s and
            (ids[:,:,0,SUBJECT]!=ids[:,:,1,SUBJECT]).all(),'Unpaired')
    require(torch.equal(ids[...,:3],ids[:,:1,:,:3].expand(-1,s,-1,-1)),'Prefix identity')
    require(torch.equal(ids[...,3:],ids[:1,:,:1,3:].expand(n,-1,k,-1)),'Suffix identity')
    require((ids[:,::2,:,:-1]==ids[:,1::2,:,:-1]).all() and
            (ids[:,::2,:,-1]!=ids[:,1::2,:,-1]).all(),'Distractor grid')
    info=dict(sources=sources, nouns=nouns, suffixes=suffixes, choices=list(map(int,choices)),
              counts=np.asarray(counts).tolist(), records=[], torch=str(torch.__version__),
              numpy=np.__version__, raw_order=['is','are','logsumexp','rank_is','rank_are'],
              patch_order=['number','control'])
    arrays=dict(prompts=ids.numpy())
    for arm in ARMS:
        for seed in SEEDS:
            for trained in (False,True):
                key=f'{arm}_{seed}_'+('trained' if trained else 'random')
                sha=checks[arm,seed] if trained else None
                net=model(arm,seed,sha)
                clean,bare,patched,err=assay(net,ids,choices,trained)
                arrays[key+'_clean']=clean
                arrays[key+'_bare']=bare
                if trained:
                    arrays[key+'_patch']=patched
                info['records'].append(dict(key=key,arm=arm,seed=seed,trained=trained,
                    checkpoint_sha256=sha,state_sha256=fingerprint(net),max_check_error=err))
                print(key,'checked',flush=True)
    require(verify_sources()==(sources,checks),'Changed inputs')
    temp=OUT/'raw.partial.npz'
    np.savez_compressed(temp,**arrays)
    info['raw_sha256']=digest(temp)
    temp.replace(OUT/'raw.npz')
    p.write_json(OUT/'index.json',info)


def verify():
    sources,checks=verify_sources()
    info=json.loads((OUT/'index.json').read_text())
    require(sources==info['sources'] and digest(OUT/'raw.npz')==info['raw_sha256'],'Archive changed')
    keys=set()
    expected={'prompts'}
    for rec in info['records']:
        key=rec['key']
        arm,seed,train=rec['arm'],rec['seed'],rec['trained']
        require(key==f'{arm}_{seed}_'+('trained' if train else 'random'),'Mismatched key')
        require(rec['checkpoint_sha256']==(checks[arm,seed] if train else None),'Bad hash')
        require(rec['max_check_error']<.0002,'Check failure')
        keys.add((arm,seed,train))
        expected.update([key+'_clean',key+'_bare'])
        if train:
            expected.add(key+'_patch')
    require(len(info['records'])==len(keys)==36 and keys=={(*k,b) for k in checks for b in (True,False)},'Cohort')
    with np.load(OUT/'raw.npz',allow_pickle=False) as archive:
        require(set(archive)==expected,'Incomplete archive')
        require(all(np.isfinite(archive[k]).all() for k in archive),'Non-finite archive')
    return info


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    actions=cli.add_mutually_exclusive_group(required=True)
    actions.add_argument('--run',action='store_true')
    actions.add_argument('--verify',action='store_true')
    args=cli.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/'.evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.run and not (OUT/'index.json').is_file():
            require(not (OUT/'raw.npz').exists(),'Existing raw results without index')
            study()
        print('Verified',len(verify()['records']),'models and controls')
