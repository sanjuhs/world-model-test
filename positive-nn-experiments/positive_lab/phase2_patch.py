"""Patch an object's hidden state in the matched ownership scenes. No fitting or updates."""
from collections import defaultdict
import json
from statistics import mean
from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence
from .fact_distance import create
from .phase2_train import OUT, KINDS, SEEDS, load, origin, sha
from .progression import write_json

DEST=OUT/'patch'
@torch.inference_mode()
def experiment(net,rows):
    deltas=defaultdict(list)
    for start in range(0,len(rows),32):
        cases=rows[start:start+32]
        n=len(cases)
        inputs=[torch.tensor(r['seq']) for r in cases]
        x=pad_sequence(inputs,batch_first=True)
        last=torch.tensor([len(y)-1 for y in inputs])
        indices=torch.arange(n)
        donor=indices^1
        same_story=indices^2
        edits=(x!=x[donor]).nonzero()[:,1].reshape(n,2)
        gold=torch.tensor([r['correct'] for r in cases])
        assert torch.equal(gold[donor],gold[same_story])
        states,_=net.encode(x)
        baseline=net.logits(states[-1][indices,last])
        for j in (0,1):
            positions=edits[:,j]
            old=x[indices,positions]
            new=old[donor]
            asked=old==gold
            assert torch.equal(asked,~asked[same_story]) and torch.equal(positions,positions[same_story])
            for exit_num in (2,4,6,7,8):
                z=states[exit_num-1].clone()
                assert torch.equal(z[indices,positions],z[same_story,positions])
                z[indices,positions]=z[donor,positions]
                for layer in net.layers[exit_num:]:
                    z,_=layer(z)
                logits=net.logits(z[indices,last])
                change=logits-baseline
                shift=change[indices,new]-change[indices,old]
                if exit_num==8: assert torch.equal(logits,baseline)
                assert torch.isfinite(shift).all()
                for i in indices[asked].tolist():
                    k=i^2
                    a=float(shift[i]); b=float(shift[k])
                    deltas[exit_num].append((a,b,a-b))
    return {str(layer):dict(pairs=len(v),target=mean(a),control=mean(b),contrast=mean(d))
                for layer,v in deltas.items() for a,b,d in [zip(*v)]}

def main():
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True,parents=True)
    rows=[r for r in create() if r['gap']==0]
    results=defaultdict(list)
    for budget in (10,20,30,40,50):
        for kind in KINDS:
            for seed in SEEDS:
                path=origin(kind,seed) if budget==10 else OUT/'fresh'/f'{kind}_{seed}'/f'{kind}_{seed}_s{budget//10+3}.pt'
                if not path.exists() or not path.with_suffix('.json').exists(): continue
                dest=DEST/f'{kind}_{seed}_{budget}M.json'
                sample=json.loads(dest.read_text()) if dest.exists() else {}
                key=sha(path)+sha(Path(__file__))+sha(Path(__file__).with_name('fact_distance.py'))
                if key!=sample.get('key'):
                    sample=dict(key=key,metrics=experiment(load(path),rows))
                    write_json(dest,sample)
                results[budget,kind].append(sample['metrics'])
                print(budget,kind,seed,sample['metrics']['2'],flush=True)
    doc=['# Does a hidden-state edit depend on the question?','',
        'Use the shortest ownership probes with 96 base scenes. Each has two swapped versions and two questions. At an object position copy its entire 64-value hidden state from the swapped scene and rerun the remaining blocks. Measure movement in the donor object’s logit relative to the original object. Repeat the same edit with the question about the other person. The edited vectors are identical across questions by causal masking.','',
        'Each row averages three runs when complete, with 384 paired edits per seed. A positive difference means the edit shifted predictions more when that person was queried. The layer-eight edit cannot reach the answer position and must have zero effect. Inspect sign and size by seed before drawing conclusions. This intervention changes a whole state. It cannot isolate a dedicated neuron or establish that the object was recalled correctly.','',
        '| Budget | Model | Runs | Layer | Queried | Other | Difference |',
        '|---|---|---:|---:|---:|---:|---:|']
    for (budget,kind),runs in results.items():
        for layer in runs[0]:
            fields=' | '.join(f"{mean(item[layer][k] for item in runs):+.6f}" for k in ('target','control','contrast'))
            doc.append(f'| {budget}M | {kind} | {len(runs)} | {layer} | {fields} |')
    (DEST/'README.md').write_text('\n'.join(doc)+'\n')
if __name__=='__main__': main()
