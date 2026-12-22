"""Compare complete training-family fit with transfer. Evaluation only."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import time

from tokenizers import Tokenizer
import torch
from . import phase2_qa as qa, phase15_train as train

OUT=train.ROOT/'checks'
ARMS=['baseline','answer','contrast']
t=train.t


def training():
    tok=Tokenizer.from_file(str(t.DATA/'tokenizer.json'))
    with (t.DATA/'train_1.jsonl').open() as src:
        rows=[r for r in map(json.loads,src) if r['mode']=='qa']
    if len(rows)!=33698 or any((r['stage'],r['split'])!=(1,'train') for r in rows):
        raise ValueError('Unexpected partition')
    return qa.prepare(rows,tok)


def aggregate(groups):
    counts=qa.summarize(groups)
    pairs=[r for r in groups if len(r['choice'])==2]
    good=sum(r['choice']==[0,1] for r in pairs)
    bad=sum(r['choice']==[1,0] for r in pairs)
    stable=sum(r['choice'][0]==r['choice'][1] for r in pairs)
    return dict(all=counts['all'],easy=counts['easy'],hard=counts['hard'],
                binary=dict(total=len(pairs),correct=good,reversed=bad,unchanged=stable,
                            tied=len(pairs)-good-bad-stable,
                            positive_margin_shift=sum(r['effects'][0]>0 for r in pairs),
                            mean_shift=mean(r['effects'][0] for r in pairs)),
                tasks={k:v for k,v in counts.items() if k.startswith('task_')})


@torch.inference_mode()
def measure(arm):
    if arm=='baseline':
        net,rec=t.load('relu_signed',101)
    else:
        net,rec=train.load(arm)
    original=t.fingerprint(net)
    train_groups,train_jobs=training()
    _,(val_groups,val_jobs)=qa.inputs()
    if (len(train_groups)!=16648 or len(val_groups)!=306 or
            {g['family'] for g in train_groups}&{g['family'] for g in val_groups}):
        raise ValueError('Split overlap or changed counts')
    data=dict(arm=arm,sha256=rec['sha256'],code=t.digest(Path(__file__)))
    for key,groups,jobs in [('validation',val_groups,val_jobs),('training',train_groups,train_jobs)]:
        output=qa.family_scores(groups,qa.predictions(net,jobs))
        data[key]=aggregate(output)
        print(arm,key,data[key]['all'],data[key]['binary'],flush=True)
    if t.fingerprint(net)!=original:
        raise ValueError('Weight mutation')
    t.p.write_json(OUT/f'fit_{arm}.json',data)


def report():
    lines=['# Can the model answer the exact questions it trained on?', '',
           'Evaluation only. Each checkpoint is frozen and scored on all 16,648 wave-one training families and all 306 disjoint validation families. Rows with a different number of variants count once per family. Training accuracy measures fit. Validation also changes the mix of tasks and their difficulty.', '',
           '| Arm | Split | Exact answers | Exact families | Choice families | Easier exact families | Harder exact families |',
           '|---|---|---:|---:|---:|---:|---:|']
    table=['| Arm | Split | Two-way families | Correct switch | Reversed switch | Unchanged | Positive shift | Mean shift, nats |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        data=json.loads((OUT/f'fit_{arm}.json').read_text())
        scored=json.loads((train.ROOT/'scores'/f'{arm}.json').read_text())
        if (data['code']!=t.digest(Path(__file__)) or data['sha256']!=scored['sha256'] or
                data['validation']['all']!=scored['qa']['all']):
            raise ValueError('Score drift')
        for split in ['training','validation']:
            row=data[split]
            a,b=row['all'],row['binary']
            def rate(c,n):
                return f'{c:,}/{n:,} ({c/n:.2%})'
            values=[rate(a['exact_hits'],a['n']),rate(a['whole_exact_hits'],a['groups']),
                    rate(a['whole_hits'],a['groups'])]
            for tier in ('easy','hard'):
                values.append(rate(row[tier]['whole_exact_hits'],row[tier]['groups']))
            lines.append(f'| {arm} | {split} | '+' | '.join(values)+' |')
            table.append(f"| {arm} | {split} | {b['total']:,} | {b['correct']:,} | {b['reversed']:,} | "
                         f"{b['unchanged']:,} | {b['positive_margin_shift']/b['total']:.1%} | {b['mean_shift']:+.5f} |")
    lines+=['','Easier means source lessons 1–2. Harder means 3–4. All answers include punctuation and EOS. Choice compares the full conditional likelihood of the alternatives.', '',
            '## Is the direction of the change useful?', '',
            'For a two-way family, take the log odds of answer A versus B in passage A, subtract the same log odds in passage B and divide by two. A positive shift means the edited fact moved preference in the desired direction. A correct switch additionally requires the preferred answer to be correct on both versions. Even a tiny shift counts towards the sign statistic. None of these diagnostics changes the gate.', '',
            *table,'','[Control](fit_baseline.json) · [Answer](fit_answer.json) · [Contrast](fit_contrast.json) · [Evaluation code](../../../phase15_fit_check.py)', '']
    (OUT/'FIT.md').write_text('\n'.join(lines))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('arm',choices=[*ARMS,'report'])
    ap.add_argument('--follow',action='store_true')
    a=ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if a.arm=='report':
        report()
    else:
        if a.follow and a.arm!='baseline':
            for _ in range(360):
                if train.path(a.arm).with_suffix('.json').is_file():
                    break
                time.sleep(5)
        measure(a.arm)
