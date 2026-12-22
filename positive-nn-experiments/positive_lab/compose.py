"""Matched action + person lookup. Frozen comparison in COMPOSE.md."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import time
from statistics import median

import torch
from torch.nn import functional as F
from curriculum import action_pairs as d
from . import scope as s
from .network import unit
from .progression import write_json

SEEDS=(461,479,491,503,521)
SETTINGS=[(a,q,r) for a in ('positive','signed') for q in ('whole','final') for r in ('repeated','unique')]
OUT=s.RUNS/'compose'


def sources():
    files=(Path(__file__),Path(d.__file__),s.ROOT/'COMPOSE.md')
    return {**s.sources(),**{p.name:s.digest(p) for p in files}}


class QueryMemory(s.Memory):
    def __init__(self,sign,mode,dim=48):
        assert mode in ('whole','final')
        assert tuple(d.VOCAB)==tuple(s.d.VOCAB)
        super().__init__(sign+'_sentence',dim)
        self.mode=mode

    def forward(self,facts,flens,query,qlens,edit=None):
        # Excluding the question from the address table makes the final-word
        # control strictly invariant to the remaining question words.
        qpos=torch.arange(query.size(1))[None,:]+1
        if edit=='no_name':
            valid=qpos<qlens[:,None]
        elif self.mode=='final' or edit=='name':
            valid=qpos==qlens[:,None]
        else:
            assert edit is None
            valid=qpos<=qlens[:,None]
        key=self.key.T[query]
        q=unit((key*(self.strength[query]*valid).unsqueeze(-1)).sum(1))
        context=s.mask(facts,'sentence').float()@(self.key.T[facts]*self.strength[facts].unsqueeze(-1))
        scores=12.*(unit(context)*q[:,None,:]).sum(-1)+4.*self.priority[facts]
        a=scores.exp()*(torch.arange(facts.size(1))[None,:]<flens[:,None])
        a=a/a.sum(1,keepdim=True)
        memory=(self.value.T[facts]*a.unsqueeze(-1)).sum(1)
        return 18.*(unit(memory)@self.read)


def padded(cols):
    width=max(map(len,cols))
    return torch.tensor([list(col)+[0]*(width-len(col)) for col in cols]),torch.tensor(list(map(len,cols)))


def batches(rows,size=64):
    for j in range(0,len(rows),size):
        x,q,y=zip(*rows[j:j+size])
        yield (*padded(x),*padded(q),torch.tensor(y))


def paired(seed):
    a=list(d.training(seed,repeated=True))
    b=list(d.training(seed,repeated=False))
    assert len(a)==len(b)==d.TRAIN_SIZE==69120
    assert all(len(x[0])==len(y[0]) and x[1:]==y[1:] for x,y in zip(a,b))
    assert Counter(i for r in a for i in r[0])==Counter(i for r in b for i in r[0])
    return {'repeated':list(batches(a)),'unique':list(batches(b))},sum(len(x)+len(q) for x,q,y in a)


def create(sign,mode,seed):
    torch.manual_seed(seed)
    return QueryMemory(sign,mode).eval()


def fit(sign,mode,seed,stream,deadline):
    model=create(sign,mode,seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.007,weight_decay=.001)
    log=[]
    for i,(*inputs,y) in enumerate(stream,1):
        if time.time()>=deadline:
            raise TimeoutError('local cutoff')
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(*inputs),y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        model.project()
        if i in (1,len(stream)) or i%200==0:
            log.append(dict(step=i,loss=loss.item()))
    return model,log


def train(deadline):
    src=sources()
    result=[]
    for seed in SEEDS:
        streams,tokens=paired(seed)
        for sign,mode,regime in SETTINGS:
            assert time.time()<deadline
            pt=OUT/f'{sign}_{mode}_{regime}_{seed}.pt'
            meta=pt.with_suffix('.json')
            if not meta.exists():
                now=time.monotonic()
                net,history=fit(sign,mode,seed,streams[regime],deadline)
                elapsed=time.monotonic()-now
                assert sources()==src
                tmp=pt.with_suffix('.part')
                torch.save(net.state_dict(),tmp)
                tmp.replace(pt)
                record=dict(sign=sign,mode=mode,regime=regime,seed=seed,history=history,
                     seconds=elapsed,training_input_tokens=tokens,parameters=sum(p.numel() for p in net.parameters()),
                     sha256=s.digest(pt),sources=src)
                write_json(meta,record)
            record=json.loads(meta.read_text())
            assert (record['sign'],record['mode'],record['regime'],record['seed'])==(sign,mode,regime,seed)
            assert record['sources']==src and record['sha256']==s.digest(pt)
            assert record['history'][-1]['step']==1080 and record['training_input_tokens']==tokens
            net=create(sign,mode,seed)
            net.load_state_dict(torch.load(pt,weights_only=True,map_location='cpu'))
            assert all(p.isfinite().all() for p in net.parameters())
            if sign=='positive':
                assert all(p.min()>=0 for p in net.parameters())
            result.append((net,record))
            print(pt.name,record['history'][-1]['loss'],flush=True)
    return result


@torch.inference_mode()
def assess(model,stream,n,novel,edit=None,audit=None):
    correct=[]
    preds=[]
    for *inputs,y in stream:
        if audit is not None:
            with audit:
                logits=model(*inputs,edit=edit)
        else:
            logits=model(*inputs,edit=edit)
        assert torch.isfinite(logits).all()
        preds.append(logits.argmax(1))
        correct.append(preds[-1]==y)
    hits=torch.cat(correct)
    scenes=hits.reshape(-1,2*n)
    assert hits.shape==novel.shape
    rec=dict(prompts=len(hits),correct=int(hits.sum()),scenes=int(scenes.all(1).sum()),n_scenes=len(scenes),
             novel=int(novel.sum()),novel_correct=int(hits[novel].sum()),
             familiar=int((~novel).sum()),familiar_correct=int(hits[~novel].sum()))
    return rec,torch.cat(preds)


def score(models):
    assert len(models)==40
    cases=d.cases(split='test')
    streams={}
    for case,rows in cases.items():
        n=d.COUNTS[case]
        assert len(rows)==400*2*n
        held=torch.tensor([d.heldout_pair(q[-1],q) for x,q,y in rows],dtype=torch.bool)
        assert (held.reshape(-1,2*n).sum(1)==(0 if case in ('unique4','familiar4') else 2)).all()
        streams[case]=list(batches(rows,128)),n,held
    pairs=torch.tensor(list(d.verb_pairs(cases['novel4'])))
    assert pairs.shape==(1600,2) and len(set(pairs.flatten().tolist()))==3200
    gold=torch.tensor([y for x,q,y in cases['novel4']])
    sample=cases['novel4'][:4]
    out=dict(sources=sources(),story=d.decode(sample[0][0]).replace(' .','.'),
             questions=[dict(question=d.decode(q),answer=d.VOCAB[y],novel=d.heldout_pair(q[-1],q)) for x,q,y in sample],
             records=[])
    for net,rec in models:
        audit=s.ForwardAudit() if rec['sign']=='positive' else None
        scores={}
        for case,args in streams.items():
            sc,preds=assess(net,*args,audit=audit if case=='novel4' else None)
            if case=='novel4':
                rec['example']=[d.VOCAB[i] for i in preds[:4]]
                a,b=pairs.T
                rec['paired']=dict(n=len(pairs),switched=int((preds[a]!=preds[b]).sum()),
                    both=int((preds[pairs]==gold[pairs]).all(1).sum()))
            scores[case]=sc
        if audit is not None:
            rec['forward']=audit.ops
        rec['scores']=scores
        args=streams['novel4']
        rec['before']=assess(create(rec['sign'],rec['mode'],rec['seed']),*args)[0]
        if rec['mode']=='whole':
            for edit in ('name','no_name'):
                rec[edit]=assess(net,*args,edit=edit)[0]
                assert rec[edit]['scenes']==0
        else:
            assert scores['novel4']['scenes']==0
        out['records'].append(rec)
        print('scored',rec['seed'],rec['sign'],rec['mode'],rec['regime'],scores['novel4']['scenes'],flush=True)
    write_json(OUT/'summary.json',out)
    render(out)


def render(info):
    def group(sign,mode,regime):
        rows=[r for r in info['records'] if (r['sign'],r['mode'],r['regime'])==(sign,mode,regime)]
        assert [r['seed'] for r in rows]==list(SEEDS)
        return rows
    def rate(rows,case):
        return f"{median(x['scores'][case]['scenes'] for x in rows)/4:.2f}%"
    def table_row(vals):
        return '| '+' | '.join(map(str,vals))+' |'
    pos=group('positive','whole','repeated')
    ref=group('positive','whole','unique')
    gains=[(x['scores']['novel4']['scenes']-y['scores']['novel4']['scenes'])/4 for x,y in zip(pos,ref)]
    strong=sum(x['scores']['novel4']['scenes']>=360 for x in pos)
    improved=sum(x>0 for x in gains)
    lines=['# Can a model combine a person and an action?', '',
       f"The nonnegative memory using all question words and repeated actors solved **{rate(pos,'novel4')}** of complete novel scenes at the median. It reached 90% on {strong}/5 seeds. The same architecture trained with one item per actor scored {rate(ref,'novel4')}. The median paired change was {median(gains):+.2f} points, with {improved}/5 seeds improving.", '',
       'Every four-fact challenge scene asks about two people performing two actions. One of the four person-action combinations never occurs in training. The correct answer comes from a full 62-word vocabulary. A complete scene requires four correct answers in both orders. Every model trains from scratch with an explicit story and question field. The whole-question memory adds up the word vectors, so it has no notion of word order inside the question.', '',
       '## Main comparison', '',
       '| Seed | Unique actors, scenes | Repeated actors, scenes | Change in points | Repeated, held pair correct |','|---|---:|---:|---:|---:|']
    for x,y,delta in zip(pos,ref,gains):
        a,b=x['scores']['novel4'],y['scores']['novel4']
        lines.append(table_row([x['seed'],f"{b['scenes']}/400",f"{a['scenes']}/400",f'{delta:+.2f}',f"{a['novel_correct']}/{a['novel']}"]))
    lines+=['','## Other conditions','','All rates are five-seed medians. Each condition uses 400 scenes. Unique tests four different people. Familiar repeats two people with familiar combinations. Novel holds out a combination. Rephrased inserts “the” in those questions. Six facts tests three people and two actions, requiring twelve correct answers per scene.', '',
       '| Vectors | Query | Training | Unique | Familiar | Novel | Rephrased | Six facts | Individual, novel |',
       '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for settings in SETTINGS:
        rows=group(*settings)
        acc=median(r['scores']['novel4']['correct']/3200 for r in rows)
        lines.append(table_row([*settings,*(rate(rows,key) for key in ('unique4','familiar4','novel4','rephrase4','novel6')),f'{100*acc:.2f}%']))
    both=median(r['paired']['both'] for r in pos)/16
    switched=median(r['paired']['switched'] for r in pos)/16
    lines+=['',f"Keeping the same person and story but changing the verb switched the positive repeated-actor model’s prediction on {switched:.2f}% of the 1,600 paired questions. It answered both versions correctly on {both:.2f}% of pairs. Both figures are medians over seeds.",'','## First held-out scene', '', '> '+info['story'],'',
        '| Question | Answer | Predicted, seed 461 | New pair |','|---|---|---|---|']
    for q,y in zip(info['questions'],pos[0]['example']):
        lines.append(table_row([q['question'],q['answer'],y,'yes' if q['novel'] else 'no']))
    lines+=['','## Interpretation','',
       f"Before training, the positive whole-question model solved a median of {median(r['before']['scenes'] for r in pos):.0f}/400 novel scenes. After training, leaving out the actor or keeping only the actor gave zero complete novel scenes in every whole-question run. Each edit makes two different targets share the same input representation. The result follows from the task and architecture.",'',
       'This is a controlled test of associative lookup. A bag of question words is enough to solve it. All words are familiar, each sentence describes one event, and the network receives the question boundary. There is no demonstration of general reasoning, independent concept neurons or open-ended generation.', '',
       '[Plan](../../COMPOSE.md) · [Data design](../../ACTION_PAIRS.md) · [Code](../../compose.py) · [Scores and hashes](summary.json)','']
    (OUT/'README.md').write_text('\n'.join(lines))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--deadline',required=True,type=int)
    args=p.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'summary.json').exists():
            raise FileExistsError('Cohort already scored')
        models=train(args.deadline)
        if time.time()<args.deadline:
            score(models)


if __name__=='__main__':
    main()
