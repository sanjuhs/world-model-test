"""Paired development check. Change only who kept what while preserving the prompt's last tokens."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import json
import random
import torch
from torch.nn.utils.rnn import pad_sequence
from tokenizers import Tokenizer
from curriculum.loader import DATA,BOS
from . import phase2_train as train
from .progression import RUNS, write_json

OUT=RUNS/'phase2'/'distance'
FILL=('The wind shook the branches of a tall tree.','A butterfly went past the open window.',
      'A little dog barked twice and then ran home.','The sun shone on the green grass.',
      'A cloud moved slowly across the sky.','Two children were singing by the lake.',
      'The light came through a gap in the curtains.','A bird flew to the garden wall.',
      'The day was warm and the street was quiet.','A few drops of rain fell on the roof.',
      'The sound of music came from far away.','The clock on the wall began to chime.')
ITEMS='apple toy book hat bag pen cup bell ring key sock ball kite coin rock spoon leaf doll coat shell rope shoe bowl boat cake scarf gift rose jar drum pear plate'.split()
NAMES='Ada Ben Max Mia Tom Amy Lily Leo Eve Finn Ella Ava'.split()

def create(n=96):
    tok=Tokenizer.from_file(str(DATA/'tokenizer.json'))
    rng=random.Random(62589)
    def ids(s): return tok.encode(s).ids
    items={w:ids(' '+w) for w in ITEMS}
    assert all(len(t)==1 for t in items.values())
    rows=[]
    for group in range(n):
        a,b=rng.sample(NAMES,2)
        x,y=rng.sample(ITEMS,2)
        fillers=rng.sample(FILL,len(FILL))
        for gap in [0,2,5,8]:
            for who in [a,b]:
                q=''.join(' '+s for s in fillers[:gap])+f'\nQ: What did {who} keep?\nA:'
                pair=[]
                for i,j in ((x,y),(y,x)):
                    prompt=f'{a} kept the {i}. {b} kept the {j}.'+q
                    seq=[BOS]+ids(prompt)
                    answer=i if who==a else j
                    assert [BOS]+ids(prompt+' '+answer)==seq+items[answer]
                    assert len(seq)<=128
                    pair.append(dict(prompt=prompt,seq=seq,correct=items[answer][0],
                      other=items[j if who==a else i][0],group=group,gap=gap))
                l,r=(p['seq'] for p in pair)
                assert len(l)==len(r) and sorted(l)==sorted(r)
                changes=[j for j in range(len(l)) if l[j]!=r[j]]
                assert len(changes)==2 and l[-8:]==r[-8:]
                for ex in pair:
                    ex['fixed']=len(l)-changes[-1]-1
                    ex['distance']=len(l)-changes[int(who==b)]-1
                rows.extend(pair)
    return rows

@torch.inference_mode()
def score(net,rows):
    results={}
    for gap in (0,2,5,8):
        cases=[r for r in rows if r['gap']==gap]
        wins=[]; greedy=[]; margins=[]
        for offset in range(0,len(cases),24):
            batch=cases[offset:offset+24]
            inputs=[torch.tensor(r['seq']) for r in batch]
            x=pad_sequence(inputs,batch_first=True)
            last=net.encode(x)[0][-1][range(len(batch)),[len(v)-1 for v in inputs]]
            scores=net.logits(last)
            assert torch.isfinite(scores).all()
            for example,logits in zip(batch,scores):
                m=float(logits[example['correct']]-logits[example['other']])
                wins.append(int(m>0))
                margins.append(m)
                greedy.append(int(logits.argmax()==example['correct']))
        results[str(gap)]=dict(prompts=len(wins),both_swaps=mean([int(all(wins[i:i+2])) for i in range(0,len(wins),2)]),
          all_four=mean([int(all(wins[i:i+4])) for i in range(0,len(wins),4)]),
          choice=mean(wins),raw_next=mean(greedy),margin=mean(margins),
          fixed=[min(r['fixed'] for r in cases),max(r['fixed'] for r in cases)],
          distance=[min(r['distance'] for r in cases),max(r['distance'] for r in cases)])
    return results

def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    rows=create()
    write_json(OUT/'prompts.json',rows)
    digest=train.sha(OUT/'prompts.json')+train.sha(Path(__file__))
    entries=defaultdict(list)
    checkpoints=[]
    for tag,kind in [('mixed64','C'),('mixed64','signed'),('tied64','tied_B'),
                     ('tied64','tied_signed'),('mixed_tied64','tied_B')]:
        for seed in train.SEEDS:
            checkpoints.append((tag,kind,seed,RUNS/tag/f'{kind}_{seed}_s4.pt'))
    for branch in ('replay','fresh'):
        for kind in train.KINDS:
            for seed in train.SEEDS:
                for stage in range(5,9):
                    checkpoints.append((f'{branch}_{(stage-3)*10}M',kind,seed,
                        train.OUT/branch/f'{kind}_{seed}'/f'{kind}_{seed}_s{stage}.pt'))
    for tag,kind,seed,path in checkpoints:
        if not path.exists() or not path.with_suffix('.json').exists(): continue
        target=OUT/f'{tag}_{kind}_{seed}.json'
        old=json.loads(target.read_text()) if target.exists() else {}
        signature=digest+train.sha(path)
        if old.get('signature')!=signature:
            if kind=='tied_signed':
                from .tied_lm import TiedLM
                state=torch.load(path,map_location='cpu',weights_only=True)
                net=TiedLM(kind,state['width'],state['depth'])
                net.load_state_dict(state['weights'])
                net.eval()
            else:
                net=train.load(path)
            old=dict(signature=signature,score=score(net,rows))
            write_json(target,old)
        entries[(tag,kind)].append(old['score'])
        print(tag,kind,seed,round(old['score']['0']['both_swaps'],4),flush=True)
    lines=['# Who kept what as the gap grows?','',
        'Development only. Each length uses the same 96 random scenes. Two people each keep one object. Swap the objects, then ask about each person in each version. Every candidate is a single token. The pair preserves the word counts, length and last eight tokens. No training on these prompts.','',
        'Choice compares the two candidate logits. A tie fails. Pair requires the correct choice before and after swapping. All four also requires both people. Next is unconstrained next-token accuracy. Distance counts intervening tokens from the relevant object. Numbers are means over available seeds. Longer gaps also introduce content and changes of position.','',
        '| Group | Model | Seeds | Distance | Choice | Pair | All four | Next |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for (tag,kind),runs in entries.items():
        for g in runs[0]:
            lo,hi=runs[0][g]['distance']
            rates=[mean(r[g][k] for r in runs) for k in ('choice','both_swaps','all_four','raw_next')]
            lines.append(f'| {tag} | {kind} | {len(runs)} | {lo}–{hi} | '+ ' | '.join(f'{r:.2%}' for r in rates)+' |')
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__': main()
