"""Recompute number-lesson results from the saved verb scores and subject states."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from . import agreement_report as agreed
from . import number_readout
from . import lesson_eval as e
from .agreement_eval import ARMS,SEEDS,require,digest

OUT=e.OUT


def criteria(warm,fresh):
    """For 120 matched quartets, 60 hits and at least 18 additional hits."""
    require(0<=warm<=120 and 0<=fresh<=120,'Bad quartet count')
    return bool(warm>=60 and warm>=fresh+18)


def stats(predictions):
    score=agreed.choice_stats(predictions)
    hits=round(score['quartet']*score['n']/2)
    require(abs(score['quartet']-2*hits/score['n'])<1.e-10,'Fractional group')
    score.update(quartet_hits=hits,groups=score['n']//2)
    return score


def readouts(data):
    require(data.shape[0:2]==(64,2),'Wrong feature count')
    return number_readout.score(data[:40],data[40:])


def row(tag,item):
    key=item['key']
    meta=e.read(OUT/(key+'.json'))
    results={'id':key,'tag':tag,'arm':item['arm'],'seed':item['seed'],'trained':item['trained'],
             'raw_sha256':meta['sha256'],'metadata_sha256':digest(OUT/(key+'.json'))}
    if item['trained']:
        results['prose']=meta['prose']
    with np.load(OUT/(key+'.npz'),allow_pickle=False) as data:
        for when in ('before','after'):
            conditions={k:stats(data[when+'_'+k]) for k in e.CONDITIONS}
            require([conditions[k]['groups'] for k in e.CONDITIONS]==[320,200,192,120],'Counts')
            conditions['readout']=[readouts(h) for h in data[when+'_subject']]
            results[when]=conditions
    return results


def details(summary,arm,warm=True):
    cohort=[r for r in summary['records'] if r['arm']==arm and r['trained']==warm]
    require([r['seed'] for r in cohort]==list(SEEDS),'Seed order')
    return cohort


def summarize():
    info,grids,items=e.verify()
    sources={str(Path(f).relative_to(e.p.ROOT.parent)):digest(Path(f)) for f in
             (__file__,agreed.__file__,number_readout.__file__,OUT/'inputs.json')}
    result=dict(sources=sources, counts=readouts(np.log1p(e.token_counts(grids))),
                nouns=info['nouns'],suffixes=info['suffixes'], records=[])
    for item in items:
        result['records'].append(row('pretrained' if item['trained'] else 'random',item))
    passed=[]
    for warm,fresh in zip(details(result,'B'),details(result,'B',False),strict=True):
        w=warm['after']['both_new']['quartet_hits']
        f=fresh['after']['both_new']['quartet_hits']
        passed.append(dict(seed=warm['seed'],warm=w,random=f,met=criteria(w,f)))
    result['primary']=dict(met=all(r['met'] for r in passed),by_seed=passed)
    return result


def avg(summary,arm,grid='both_new',key='quartet',when='after',warm=True):
    return mean(r[when][grid][key] for r in details(summary,arm,warm))


def transfer(summary,arm):
    return mean(r['prose']['after']-r['prose']['before'] for r in details(summary,arm))


def render(s):
    primary=s['primary']
    verdict='met' if primary['met'] else 'missed'
    lines=['# Can a short grammar lesson transfer to new words?', '',
        f"**The fully nonnegative model B {verdict} the target.** Each of three seeds had to solve 60 or more of the 120 new groups and beat a model given only the grammar lesson by at least 18 groups. Every group requires all four choices to be correct.",'',
        '> The cat beside the boat …', '>', '> The cats beside the boat …', '>', '> The cat beside the boats …', '>', '> The cats beside the boats …', '',
        'The intended verbs in order are “is”, “are”, “is” and “are”. The nouns in this example were familiar in pretraining. Neither cat nor boat appeared in the lesson. No complete prefix in the comparison occurred in the pretraining text. All sentences have the same structure, so a rule looking at just the first noun can succeed.', '',
        '## Primary comparison', '']
    def table(headers,rows):
        lines.extend([agreed.line(headers),agreed.line(['---']+['---:']*(len(headers)-1))])
        lines.extend(agreed.line(r) for r in rows)
        lines.append('')
    table(['Seed','Pretraining + lesson','Lesson only','Difference','Passed'],
          [[r['seed'],r['warm'],r['random'],r['warm']-r['random'],'Yes' if r['met'] else 'No']
           for r in primary['by_seed']])
    lines.extend(['## What transferred?', '',
        'The earlier [frozen-model probe](../agreement/README.md) became the teaching set. Starting from each of 18 pretrained language models and 18 fresh eight-layer controls, we ran 160 updates. Each model saw all 1,280 teaching prompts four times, with the same batch order. The loss used the correct next verb across all 4,096 tokens. Evaluation compares “is” against “are”. Ties fail.', '',
        'The table shows the mean percentage of complete four-prompt groups across three seeds. Before is the pretrained model on the new subjects and places, before any lessons. The next four columns start from those same models after the lesson, with 320, 200, 192 and 120 groups. The last column gives the fresh controls on the same 120 new groups after identical instruction.', ''])
    table(['Model','Before','Familiar','New place','New subject','Both new','Lesson only'],
          [[arm,f"{avg(s,arm,when='before'):.2%}",*[f'{avg(s,arm,g):.2%}' for g in e.CONDITIONS],
            f"{avg(s,arm,warm=False):.2%}"] for arm in ARMS])
    lines.extend(['## Did ordinary story prediction suffer?', '',
        'These columns measure the pretrained models after instruction on new subjects in new locations. An individual choice needs the correct verb to beat the alternative. A pair requires both subject forms correct with the same ending. Rank one requires the correct verb to be a highest-scoring token out of all 4,096 tokens. Many other next words would also be possible in natural text.', '',
        'The prose column measures the increase in loss on fourth-stage validation stories relative to the original pretrained model. Positive values mean worse prediction. The last column counts feedforward units that never exceeded 0.000001 during fourth-stage validation, summed over all three adapted models of each type.', ''])
    table(['Model','Choice','Pair','Rank one','Prose Δ (nats/token)','Silent units'],
        [[arm,*[f"{avg(s,arm,key=k):.2%}" for k in ('choice','pair','rank_one')],
          f'{transfer(s,arm):+.3f}',
          f"{sum(r['prose']['silent'] for r in details(s,arm))} / {sum(r['prose']['units'] for r in details(s,arm)):,}"] for arm in ARMS])
    worse=[arm for arm in ARMS if transfer(s,arm)>.10]
    if worse:
        lines.extend(['**Specialization warning.** Mean prose loss rose by more than 0.10 nats per token for '+', '.join(worse)+'. Keep the original language checkpoints for general text.', ''])
    lines.extend(['## All seeds', '',
        'The two columns on the left give complete groups out of 120 before and after the lesson, starting from the pretrained model. The third uses the freshly initialized model after the lesson. Prose loss uses the same validation stories before and after the lesson, in nats per token.', ''])
    rows=[]
    for arm in ARMS:
        for w,f in zip(details(s,arm),details(s,arm,False),strict=True):
            rows.append([arm,w['seed'],*[r[when]['both_new']['quartet_hits'] for r,when in
                ((w,'before'),(w,'after'),(f,'after'))],f"{w['prose']['before']:.3f}",f"{w['prose']['after']:.3f}"])
    table(['Model','Seed','Before','After','Lesson only','Prose before','Prose after'],rows)
    lines.extend(['## Can we read number at the noun itself?', '',
        'An external classifier sees both forms of the 40 teaching nouns. It then predicts the number of 24 other noun pairs. The score requires both forms correct. We read the subject itself, before any later words can influence it. A single coordinate is selected on teaching nouns alone. The other classifier compares the distances to the two class averages using all 64 coordinates. Both methods receive labels. Neither measures whether the model uses those labels in a sentence.', '',
        f"Using only four log token counts per noun, the single-coordinate method scored {s['counts']['single']['pair']:.2%} and the class averages scored {s['counts']['centroid']['pair']:.2%}. Token counts include subword uses. The tables below show pretrained starts. The [complete record](summary.json) also includes all randomly initialized versions, selected indices and individual-word margins.", ''])
    for method,label in [('single','One coordinate'),('centroid','All coordinates')]:
        lines.extend(['### '+label,'','Layer zero is the embedding. All numbers are percentages, averaged across seeds.',''])
        rows=[]
        for arm in ARMS:
            for when in ('before','after'):
                rows.append([arm,when,*[f"{100*mean(r[when]['readout'][i][method]['pair'] for r in details(s,arm)):.1f}" for i in range(9)]])
        table(['Model','Lesson',*range(9)],rows)
    lines.extend(['## Limits', '',
        'This is an exploratory supervised continuation. The same prompts repeat across seeds. The fresh words can occur in pretraining, and the template leaves the subject in a fixed position. The external readouts use a residual coordinate or many coordinates together. They do not identify a dedicated neuron. Each comparison keeps all predefined seeds, tests only the last checkpoint and uses no held-out results to select training examples.', '',
        '[Protocol](../../NUMBER_LESSONS.md) · [Data](../../NUMBER_TRANSFER_DATA.md) · [Trainer](../../number_lessons.py) · [Frozen evaluation](../../lesson_eval.py) · [Readouts](../../number_readout.py) · [Scoring](../../lesson_report.py) · [Sources and hashes](inputs.json) · [All scores](summary.json)',''])
    return '\n'.join(lines)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    result=summarize()
    report=render(result)
    if args.write:
        e.p.write_json(OUT/'summary.json',result)
        (OUT/'README.md').write_text(report)
    require(e.read(OUT/'summary.json')==result and (OUT/'README.md').read_text()==report,
            'Saved lesson summary differs')
    print('Verified',len(result['records']),'models with paired measurements')
