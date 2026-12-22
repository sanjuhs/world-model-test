"""Frozen test of the final agreement lesson checkpoints. No tuning or selection."""
from __future__ import annotations

import argparse
import fcntl
import json
import time
from pathlib import Path

import numpy as np
import torch

from curriculum import agreement, number_transfer
from . import agreement_eval as a
from . import number_lessons as teach
from . import progression as p
from .agreement_eval import require, digest, fingerprint

OUT=p.RUNS/'lesson_eval'
TRAIN=p.RUNS/'number_lessons'
PLAN=p.ROOT/'NUMBER_LESSONS.md'
PLAN_SHA='5ba3ed48500fad6dbccc7195dce54222252c63a62b59a3a3af4116c5af323eba'
CONDITIONS=('known','new_places','new_subjects','both_new')


def read(f):
    return json.loads(f.read_text())


def cross(old,new):
    """Use the exact same BOS, article and nouns as in the two source arrays."""
    require(old.shape[2:]==new.shape[2:]==(2,6), 'Wrong grid shape')
    require(np.array_equal(old[0,0,0,:2],new[0,0,0,:2]),'BOS or article')
    def split(x):
        return set(x[...,2].ravel()), set(x[...,-1].ravel())
    groups=(*split(old),*split(new))
    require(len(set.union(*groups))==sum(map(len,groups)), 'Noun reused')
    def merge(subject,location):
        n,s=len(subject),location.shape[1]
        result=np.empty((n,s,2,6),dtype=np.int64)
        result[...,:3]=subject[:,:1,:,:3]
        result[...,3:]=location[:1,:,:,3:]
        require(np.all((result[:,:,0]!=result[:,:,1])==(np.arange(6)==2)), 'Subject swap')
        require(np.all((result[:,::2]!=result[:,1::2])==(np.arange(6)==5)), 'Distractor swap')
        return result
    grids=dict(zip(CONDITIONS,[merge(x,y) for x in (old,new) for y in (old,new)]))
    require(np.array_equal(grids['known'],old) and np.array_equal(grids['both_new'],new),'Grid identity')
    return grids


def inputs():
    require(digest(PLAN)==PLAN_SHA,'Lesson protocol changed')
    index=a.verify()
    old,n0,s0,choices0,_=agreement.build()
    new,n1,s1,choices1,_=number_transfer.build()
    require(list(choices0)==list(choices1)==index['choices'],'Continuation mismatch')
    grids=cross(old,new)
    with np.load(a.OUT/'raw.npz',allow_pickle=False) as raw:
        require(np.array_equal(raw['prompts'],old),'Changed original prompts')
    files=[Path(__file__),Path(teach.__file__),Path(number_transfer.__file__),PLAN,a.OUT/'index.json']
    sources={**index['sources'], **{str(f.relative_to(p.ROOT.parent)):digest(f) for f in files}}
    manifest=read(p.DATA/'manifest.json')
    for suffix in ('jsonl','bin'):
        name='val_4.'+suffix
        require(digest(p.DATA/name)==manifest['sha256'][name],name)
    orders=set()
    for item in index['records']:
        key=item['key']
        path=TRAIN/f'{key}.json'
        meta=read(path)
        require(meta['start_checkpoint_sha256']==item['checkpoint_sha256'] and
                meta['start_state_sha256']==item['state_sha256'], 'Different initialization '+key)
        require(meta['steps']==160 and len(meta['epoch_loss'])==4 and
                digest(path.with_suffix('.pt'))==meta['checkpoint_sha256'],'Training incomplete '+key)
        orders.add(meta['order_sha256'])
        sources[str(path.relative_to(p.ROOT.parent))]=digest(path)
    require(len(orders)==1,'Unequal training orders')
    info=dict(sources=sources,order_sha256=orders.pop(),choices=index['choices'],
              nouns=[n0,n1],suffixes=[s0,s1],raw_order=index['raw_order'],
              torch=str(torch.__version__), numpy=np.__version__)
    return json.loads(json.dumps(info)),grids,index['records']


def token_counts(grids):
    ids=np.concatenate([grids[k][:,0,:,2] for k in ('known','both_new')])
    return np.stack([np.bincount(np.fromfile(p.DATA/f'train_{stage}.bin',dtype='<u2'),
                                   minlength=p.VOCAB)[ids] for stage in range(1,5)],axis=-1)


@torch.inference_mode()
def predict(net,rows,choices):
    n,s,k,t=rows.shape
    logits=[]
    for batch in torch.as_tensor(rows,dtype=torch.long).reshape(-1,t).split(256):
        states,_=net.encode(batch)
        for x in states:
            a.check_tensor(x,net.kind!='signed')
        logits.append(a.readout(net,states[-1][:,-1],choices))
    return torch.cat(logits).view(n,s,k,5).numpy()


@torch.inference_mode()
def subject_states(net,grids):
    x=torch.as_tensor(np.concatenate([grids[k][:,0,:,:3] for k in ('known','both_new')]))
    ids=x.flatten(0,1)
    states,_=net.encode(ids)
    stack=torch.stack([a.rms(net.embedding[ids]),*states])[:,:,-1,:]
    a.check_tensor(stack,net.kind!='signed')
    return stack.reshape(9,len(x),2,-1).numpy()


def start_and_finish(item,cohort):
    arm,seed,train=item['arm'],item['seed'],item['trained']
    start=a.model(arm,seed,item['checkpoint_sha256'])
    end=teach.load(arm,seed,train,cohort=cohort)
    meta=read(TRAIN/(item['key']+'.json'))
    require(fingerprint(start)==item['state_sha256'] and fingerprint(end)==meta['state_sha256'],
            'Weight identity')
    return start,end


def prose_check(net,item,validation):
    tag,arm,seed=a.group(item['arm']),item['arm'],item['seed']
    path=p.RUNS/tag/f'{arm}_{seed}_s4.json'
    exam=read(a.EXAM)['results']
    row=next(x for x in exam if (x['group'],x['model'],x.get('seed'))==(tag,arm,seed))
    require(digest(path)==row['stage_sha256'][path.name],'Initial validation metadata')
    orig=read(path)['validation']
    latest=p.evaluate(net,validation)
    require(orig['prose_targets']==latest['prose_targets'] and orig['targets']==latest['targets'],
            'Wrong validation set')
    return dict(before=orig['layers'][-1]['prose_ce'],after=latest['layers'][-1]['prose_ce'],
                count=latest['prose_targets'],units=sum(q['units'] for q in latest['layers']),
                silent=sum(q['silent'] for q in latest['layers']))


def run(deadline):
    # Freeze all 36 training records before any scoring. Save one independent
    # block at a time so a restart can verify and reuse completed blocks.
    info,grids,items=inputs()
    lockfile=OUT/'inputs.json'
    if lockfile.exists():
        require(read(lockfile)==info,'Inputs changed')
    else:
        p.write_json(lockfile,info)
    validation=p.dataset(4,'val')
    cohort=teach.inputs()
    with np.load(a.OUT/'raw.npz',allow_pickle=False) as prior:
        for item in items:
            key=item['key']
            loc=OUT/(key+'.json')
            raw=loc.with_suffix('.npz')
            if loc.exists():
                require(read(loc)['sha256']==digest(raw),'Saved record differs '+key)
                continue
            require(time.time()<deadline,'Evaluation deadline')
            start,end=start_and_finish(item,cohort)
            data={}
            rec={'key':key,'arm':item['arm'],'seed':item['seed'],'trained':item['trained']}
            for period,net in [('before',start),('after',end)]:
                before=fingerprint(net)
                require(not net.training and torch.all(net.gain==1),'Inactive model')
                for param in net.parameters():
                    a.check_tensor(param,net.kind!='signed')
                for tag,rows in grids.items():
                    data[period+'_'+tag]=(prior[key+'_clean'] if tag=='known' and period=='before'
                                          else predict(net,rows,info['choices']))
                data[period+'_subject']=subject_states(net,grids)
                if item['trained'] and period=='after':
                    rec['prose']=prose_check(net,item,validation)
                require(fingerprint(net)==before,'Update during evaluation')
            tmp=OUT/(key+'.temp.npz')
            np.savez_compressed(tmp,**data)
            tmp.replace(raw)
            rec['sha256']=digest(raw)
            p.write_json(loc,rec)
            print(key,'saved',flush=True)
    require(teach.inputs()==cohort,'Training metadata or inputs changed during scoring')


def verify():
    info,grids,items=inputs()
    require(read(OUT/'inputs.json')==info,'Index changed')
    expected={period+'_'+tag for period in ('before','after') for tag in (*CONDITIONS,'subject')}
    for item in items:
        key=item['key']
        meta=read(OUT/(key+'.json'))
        raw=OUT/(key+'.npz')
        require(all(meta[k]==item[k] for k in ('key','arm','seed','trained')) and
                digest(raw)==meta['sha256'],'Output identity')
        with np.load(raw,allow_pickle=False) as arrays:
            require(set(arrays)==expected,'Incomplete output')
            for field in arrays:
                x=arrays[field]
                tag=field.split('_',1)[1]
                shape=(9,sum(map(len,info['nouns'])),2,64) if tag=='subject' else (*grids[tag].shape[:3],5)
                require(tuple(x.shape)==shape and np.isfinite(x).all(),field)
    return info,grids,items


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    actions=cli.add_mutually_exclusive_group(required=True)
    actions.add_argument('--run',action='store_true')
    actions.add_argument('--verify',action='store_true')
    cli.add_argument('--deadline',type=int)
    args=cli.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/'.evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.run:
            require(args.deadline and time.time()<args.deadline,'Missing or expired deadline')
            run(args.deadline)
        print('Verified',len(verify()[2]),'paired comparisons')
