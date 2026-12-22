"""Recheck the saved Phase 0.5 masks on v1 validation with category probability as the outcome.

From positive-nn-experiments, run PYTHONPATH=. .venv/bin/python -B positive_lab/runs/phase05_review/check_mass.py
"""
import json
import math
from pathlib import Path
from statistics import mean

import torch
from positive_lab import phase05_features as f


def effect(logits, gold, group):
    lp = logits.log_softmax(-1)
    mass = lp[:,group].logsumexp(-1)
    return torch.stack([lp.gather(1,gold[:, None]).squeeze(1), mass, 100*mass.exp()], dim=1)


@torch.inference_mode()
def measure(row, meta, batches):
    net, rec = f.train.load(row['kind'],row['seed'])
    assert row['checkpoint_sha256'] == rec['sha256']
    ids = meta['ids']
    _, (h,u,clean,gold)=f.collect(net,batches,ids)
    assert gold.numel()==sum(row['noun_counts'])
    down = net.layers[-1].down
    torch.testing.assert_close(clean,u+h@down,rtol=1e-5,atol=1e-5)
    measurements = []
    for m in row['masks']:
        c=meta['classes'].index(m['category'])
        _,held=f.split(ids,m['fold'])
        keep=torch.isin(gold,torch.tensor(held))
        y=gold[keep]
        group=ids[8*c:8*(c+1)]
        base = effect(net.logits(clean[keep]),y,group)
        entry=dict(category=m['category'],fold=m['fold'],imbalance=m['imbalance'])
        for arm in ('selected','control'):
            tmp=h[keep].clone()
            tmp[:,m[arm]]=0.
            changed=effect(net.logits(u[keep]+tmp@down),y,group)
            target,other=f.class_delta(f.noun_means(base-changed,y,held),c)
            # Check both the target and off-category exact-word loss against the original experiment.
            for val,key in ((target,'target'),(other,'other')):
                assert abs(val[0].item()-m[arm+'_effect']['ce'][key])<2e-5
            entry[arm]=dict(target=target.tolist(),other=other.tolist(),gap=(target-other).tolist())
        entry['adjusted']=[a-b for a,b in zip(entry['selected']['gap'],entry['control']['gap'])]
        assert abs(entry['adjusted'][0]-m['adjusted'])<2e-5
        measurements.append(entry)
    assert len(measurements)==16
    def average(values):
        return [mean(x) for x in zip(*values)]
    return dict(kind=row['kind'],seed=row['seed'],checkpoint=rec['sha256'],
                selected_target=average(m['selected']['target'] for m in measurements),
                control_target=average(m['control']['target'] for m in measurements),
                adjusted=average(m['adjusted'] for m in measurements),folds=measurements)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    original=json.loads((f.OUT/'results.json').read_text())
    assert original['inputs']==f.inputs()
    batches=[b for i in range(1,5) for b in f.p.dataset(i,'val')]
    results=[]
    for row in original['results']:
        result=measure(row,original['inputs'],batches)
        print(result['kind'],result['seed'],result['selected_target'],result['adjusted'],flush=True)
        results.append(result)
    assert len(results)==6
    report=dict(metrics=['gold log probability loss in nats','eight-noun category log probability loss in nats',
                         'eight-noun category probability loss in percentage points'],
                sign='intact minus ablated, positive if removal reduced probability',
                inputs_sha256=f.train.digest(f.OUT/'results.json'),
                probe_sha256=f.train.digest(Path(__file__)),results=results)
    Path(__file__).with_name('mass.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
