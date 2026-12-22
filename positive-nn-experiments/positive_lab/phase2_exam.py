"""Freeze and compare the complete shuffled Tied B cohort on the original, already-used v1 exam."""
from collections import defaultdict
from statistics import mean
from .phase2_train import OUT, SEEDS, load, origin, sha
from . import progression as p, final_exam as fe
from .examiner import complete,Tokenizer,TOKENIZER
import json
import torch

def score():
    torch.set_num_threads(1)
    folder=OUT/'mixed_exam'
    folder.mkdir(exist_ok=True,parents=True)
    manifest=p.DATA/'manifest.json'
    expected=json.loads(manifest.read_text())['parts']
    schedule=json.loads((p.RUNS/'mixed64'/'schedule.json').read_text())
    assert schedule['index_sha256']=='63dc7fb428595d3262dae5f851fff71a25ba92942d0d5081639a84efff09f78c'
    states=[]
    for seed in SEEDS:
        path=origin('tied_B',seed)
        for stage in range(1,5):
            f=path.with_name(f'tied_B_{seed}_s{stage}.json')
            result=json.loads(f.read_text())
            assert result['steps']==schedule['steps'][stage-1] and result['depth']==2*stage
            assert result['targets']==expected[f'train_{stage}']['tokens']
            assert result['sha256']['manifest.json']==sha(manifest)
            assert result['seed']==seed and result['kind']=='tied_B'
        net=load(path)
        assert all(torch.isfinite(x).all() and x.min()>=0 for x in net.parameters())
        states.append((seed,net,sha(path)))
    token=Tokenizer.from_file(str(TOKENIZER))
    rows=[]
    ref=json.loads((fe.OUT/'results.json').read_text())['results']
    selected=[r for r in ref if (r['group'],r['model']) in
            [('baseline','previous-token'),('mixed64','C'),('mixed64','signed'),
             ('growing64','C'),('tied64','tied_B')]]
    batches={s:p.dataset(s,'test') for s in range(1,5)}
    for seed,net,signature in states:
        sums=fe.evaluate(batches,net=net)
        assert sums['aggregate']['all']['tokens']==257515
        examples=[dict(prompt=t,generate=True) for t in ('Once upon a time',
            'Betty hid the sugar in a box. Her brother looked under the bed. Then he',
            'The little red dog ran into the kitchen.','"Where is my ball?" asked Tom.')]
        complete(net,token,examples,48)
        rows.append(dict(group='mixed_tied64',model='tied_B',seed=seed,checkpoint_sha256=signature,
                         samples=examples,**sums))
    p.write_json(folder/'results.json',rows)
    by_group=defaultdict(list)
    for r in [*selected,*rows]:
        by_group[r['group'],r['model']].append(r['aggregate'])
    doc=['# The shuffled Tied B comparison','',
         'One frozen eight-layer checkpoint per seed. The v1 exam has appeared in previous reports. Treat this follow-up as exploratory. Each mean averages per-run perplexity on the same 257,515 targets, including 102,750 story targets. Lower is better. All neural runs saw the same original 10,001,748 training targets once.','',
         '| Schedule | Model | Runs | All | Story | Exercises |',
         '|---|---|---:|---:|---:|---:|']
    for (tag,kind),items in by_group.items():
        scores=[mean(d[t]['ppl'] for d in items) for t in ('all','prose','exercises')]
        doc.append(f'| {tag} | {kind} | {len(items)} | '+' | '.join(f'{x:.3f}' for x in scores)+' |')
    doc+=['','## Greedy continuations from all three seeds','',
          'Each excerpt includes its prompt. Decoding stops after 48 new tokens or the end marker. No sample was filtered.','']
    for row in rows:
        doc.extend([f"### Seed {row['seed']}",''])
        for s in row['samples']:
            doc.extend(['> '+(s['prompt']+s['completion']).replace('\n','\n> '),''])
    (folder/'README.md').write_text('\n'.join(doc)+'\n')
    print('\n'.join(doc[:13]),flush=True)
if __name__=='__main__': score()
