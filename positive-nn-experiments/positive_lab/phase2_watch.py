"""Local validation monitor. Evaluates completed milestones only. Never opens v2 test data."""
import argparse
from collections import defaultdict
import datetime
import fcntl
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
from tokenizers import Tokenizer
import torch
from . import progression as p, context_v2, context_check, final_exam
from .phase2_train import OUT,V2,KINDS,SEEDS,origin,load,sha
from .examiner import complete
from curriculum.loader import windows,_pad,IGNORE

MET=OUT/'metrics'
def story_val():
    groups=defaultdict(list)
    for stage in range(1,5):
        base=V2/f'val_{stage}'
        ids=np.memmap(base.with_suffix('.bin'),dtype='<u2',mode='r')
        for r in map(json.loads,base.with_suffix('.jsonl').open()):
            if r['source'] not in ('stories','dialogue','creative'): continue
            for x,y in windows(ids[r['offset']:r['offset']+r['tokens']],'lm',128):
                groups[len(x)//8].append((x,y))
    batches=[]
    for items in groups.values():
        for i in range(0,len(items),24):
            x,y=_pad(items[i:i+24])
            batches.append((torch.from_numpy(x),torch.from_numpy(y),
                torch.ones(int((y!=IGNORE).sum()),dtype=torch.bool)))
    return batches

def jobs():
    for kind in KINDS:
        for seed in SEEDS:
            yield 'original',kind,seed,10,origin(kind,seed)
            for branch,stop in (('fresh',9),('replay',6)):
                if branch=='replay' and seed!=101: continue
                for stage in range(5,stop):
                    path=OUT/branch/f'{kind}_{seed}'/f'{kind}_{seed}_s{stage}.pt'
                    yield branch,kind,seed,10*(stage-3),path

def render(values,active):
    now=datetime.datetime.now().astimezone().isoformat(timespec='seconds')
    doc=['# Positive language models · second study','',
         f'Local validation snapshot at {now}. Measured {len(values)} of 48 planned model checkpoints including nine starting models.','',
         'The original rows used 10M targets each. Replay repeats the same 10M training examples once in a new order. Fresh continues the same initial models through four waves of about 10M new targets. All three use the original 128-token context. Wider models and longer windows are independent pilots.','',
         '## What is training','']
    for key in ('mixed_101','mixed_202','mixed_303','width128','replay_C','replay_signed','replay_tied_B','fresh_C','fresh_signed','fresh_tied_B','windows'):
        log=OUT/(key+'.log')
        if not log.exists(): continue
        lines=log.read_text().splitlines()
        latest=lines[-1] if lines else 'Waiting for input'
        if 'Measured' in latest: latest=latest.split('Measured')[0]+'saved validation metrics'
        if 'Start {' in latest: latest=latest.split('Start {')[0]+'loading training wave'
        doc.append(f'- [{key}]({log.name}) · {latest[:145]}')
    doc.extend(['','## Frozen comparisons','',
                'Each value is a mean over available seeds. One-seed numbers are provisional. PPL is perplexity, lower is better. Old and new story columns use different validation stories. Compare down each column. The 8-token gain measures earlier-prefix help for 45,429 matched v1 positions, mostly exercise text. Higher is better.','',
                '| Branch | Model | Targets | Seeds | V1 PPL | V1 story PPL | V2 story PPL | 8-token gain |',
                '|---|---|---:|---:|---:|---:|---:|---:|'])
    groups=defaultdict(list)
    for value in values: groups[value['budget'],value['branch'],value['kind']].append(value)
    for (budget,branch,kind),items in sorted(groups.items()):
        avg=lambda k: statistics.mean(i[k] for i in items)
        doc.append(f"| {branch} | {kind} | {budget}M | {len(items)} | {avg('all'):.2f} | {avg('old'):.2f} | {avg('new'):.2f} | {avg('gain'):+.5f} |")
    doc.extend(['','Compare each constrained model with signed at the same budget and also with signed at 10M. Reaching the latter is a lower bar. No threshold establishes readability. A difference that disappears on new scenes is weak evidence.','',
    '[Individual records and completions](metrics/) · [Context probe](../context_v2/README.md) · [Ownership and distance](distance/README.md) · [Original held-out comparison](mixed_exam/README.md) · [Corpus](../../../corpus_v2/README.md)','',
    '## Story continuations','',
    'Fixed prompts and greedy decoding. All three seeds are saved in the metrics folder. Below is seed 101 for each model, with the prompt included.',''])
    for row in values:
        if row['seed']==101:
            doc.append(f"### {row['kind']} · {row['branch']} · {row['budget']}M")
            doc.append('')
            for txt in row['samples']:
                doc.extend(['> '+txt.replace('\n','\n> '),''])
    path=OUT/'README.md'
    path.with_suffix('.md.part').write_text('\n'.join(doc)+'\n')
    path.with_suffix('.md.part').replace(path)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--follow',action='store_true')
    cfg=parser.parse_args()
    torch.set_num_threads(1)
    MET.mkdir(exist_ok=True,parents=True)
    lock=(MET/'watch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tok=Tokenizer.from_file(str(V2/'tokenizer.json'))
    val=[batch for i in range(1,5) for batch in p.dataset(i,'val')]
    fresh=story_val()
    probe=context_v2.prepare()[0]['8'][0]
    fingerprints=sha(Path(__file__))+sha(V2/'manifest.json')+sha(p.DATA/'manifest.json')
    last=time.monotonic()
    last_checked=None
    while True:
        values=[]
        cutoffs=[]
        for branch,kind,seed,budget,cp in jobs():
            if not cp.exists() or not cp.with_suffix('.json').exists(): continue
            dest=MET/f'{branch}_{kind}_{seed}_{budget}M.json'
            data=json.loads(dest.read_text()) if dest.exists() else {}
            key=fingerprints+sha(cp)
            if data.get('signature')!=key:
                net=load(cp)
                v1=final_exam.score_stage(val,net=net)
                v2=final_exam.score_stage(fresh,net=net)
                gain=context_check.evaluate(net,probe)['total']['gain']
                samples=[dict(prompt=q,generate=True) for q in ('Once upon a time',
                  'Betty hid the sugar in a box. Her brother looked under the bed. Then he',
                  '"Where is my ball?" asked Tom.','The red dog ran into the kitchen.')]
                complete(net,tok,samples,48)
                data=dict(branch=branch,kind=kind,seed=seed,budget=budget,signature=key,
                    all=v1['all']['ppl'],old=v1['prose']['ppl'],new=v2['all']['ppl'],gain=gain,
                    new_story_tokens=v2['all']['tokens'],samples=[r['prompt']+r['completion'] for r in samples])
                p.write_json(dest,data)
                print(dest.name,'v1 prose',data['old'],'v2 prose',data['new'],'gain',gain,flush=True)
                last=time.monotonic()
            values.append(data)
            cutoffs.append(key)
        render(values,len(values)<48)
        if len(values)>=9 and cutoffs!=last_checked:
            for module in ('fact_distance','phase2_qa'):
                if (p.ROOT/f'{module}.py').exists():
                    result=subprocess.run([sys.executable,'-Bu','-m','positive_lab.'+module])
                    if result.returncode: print('Check diagnostic',module,result.returncode,flush=True)
            last_checked=cutoffs
        if len(values)==48 or not cfg.follow: break
        if time.monotonic()-last>7200: raise TimeoutError('No new model checkpoint for two hours')
        time.sleep(55)

if __name__=='__main__': main()
