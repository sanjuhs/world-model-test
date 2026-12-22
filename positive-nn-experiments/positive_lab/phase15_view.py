"""Build a self-contained viewer of all v2 validation families, excluding training records."""
import json
from pathlib import Path
from tokenizers import Tokenizer
from .phase15_train import ROOT,t

ARMS=('baseline','answer','contrast')


def payload(arms=ARMS):
    token=Tokenizer.from_file(str(t.DATA/'tokenizer.json'))
    cases={}
    for i in range(1,5):
        for r in map(json.loads,(t.DATA/f'val_{i}.jsonl').open()):
            if r['mode']=='qa':
                cases[r['id']]=r
    if len(cases)!=636:
        raise ValueError('Expected 636 questions')
    groups=[]
    summary=[]
    for arm in arms:
        data=json.loads((ROOT/'scores'/f'{arm}.json').read_text())
        metrics=data['v2']['by_source']['all']
        summary.append(dict(arm=arm,prose=data['language']['prose']['ppl'],exact=metrics['correct'],
                            families=metrics['exact_families'],pairs=data['v1_swaps']['both_correct'],
                            repeated=metrics['repeated_complete'],choice=metrics['forced_families']))
        for j,g in enumerate(data['v2']['groups']):
            rows=[cases[i] for i in g['ids']]
            questions=[r['prompt'].split('\nQ: ')[1].split('\nA:')[0] for r in rows]
            if len(set(questions))!=1 or [r['answer'] for r in rows]!=g['answers']:
                raise ValueError('QA alignment')
            if arm==arms[0]:
                groups.append(dict(key=g['family'],task=g['task'].replace('_',' '),question=questions[0],
                                   passages=[r['prompt'].split('\nQ: ')[0] for r in rows],
                                   answers=[r['answer'].strip() for r in rows],models=[]))
            if groups[j]['key']!=g['family']:
                raise ValueError('Family order')
            output=[(token.decode(ids).strip() or '∅')+(' …' if ids[-1]!=3 else '') for ids in g['generated_ids']]
            groups[j]['models'].append(dict(output=output,hit=[idx==i for i,idx in enumerate(g['greedy'])],
                                            picks=g['choice'],logp=g['logp'],repeated=g['repeated_complete']))
    if len(groups)!=306 or any(len(g['models'])!=len(arms) for g in groups):
        raise ValueError('Missing groups')
    return dict(summary=summary,groups=groups)


def render(data):
    html=Path(__file__).with_name('phase15_view.html').read_text()
    return html.replace('/*RESULTS*/',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c'))


if __name__=='__main__':
    (ROOT/'index.html').write_text(render(payload()))
