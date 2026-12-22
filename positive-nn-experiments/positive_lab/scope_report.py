"""Render the frozen, complete retrieval cohort without model execution."""
import json
from statistics import median
from .scope import OUT, ARMS, MEMORIES, SEEDS, sources, digest


def render():
    data=json.loads((OUT/'summary.json').read_text())
    assert data['sources']==sources()
    records=data['records']
    assert len(records)==len(SEEDS)*len(ARMS)
    for r in records:
        assert r['sha256']==digest(OUT/f"{r['arm']}_{r['seed']}.pt")
        assert r['before']['n_scenes']==450
        assert all(m['n_scenes']==450 for m in r['scores'].values())
    groups={arm:[r for r in records if r['arm']==arm] for arm in ARMS}
    assert all(tuple(x['seed'] for x in group)==SEEDS for group in groups.values())
    def rates(arm,case):
        return [x['scores'][case]['scenes']/450 for x in groups[arm]]
    def pct(value):
        return f'{100*value:.2f}%'
    def med(arm,case):
        return pct(median(rates(arm,case)))
    def line(values):
        return '| '+' | '.join(map(str,values))+' |'
    differences=[a-b for a,b in zip(rates('positive_sentence','brief3'),rates('positive_all','brief3'))]
    improved=sum(v>0 for v in differences)
    success=sum(v>=.9 for v in rates('positive_sentence','brief3'))
    pos=groups['positive_sentence']
    median_change=median(differences)
    txt=['# Does a separate address for each word help retrieval?', '',
         f"**{success} of five nonnegative sentence runs passed.** The median was {med('positive_sentence','brief3')} of complete scenes, compared with {med('positive_all','brief3')} when each address included the full preceding text. The median paired change was {100*median_change:+.2f} percentage points. {improved} of five seeds improved.", '',
         'This model gives each word an address made from preceding words. It compares the final name with the addresses and uses the resulting attention to read the answer. Its projections and word preferences are learned. The address ranges are hand-designed. The sentence version explicitly uses periods. This task always puts the queried name at the end and gives each person one relevant object. No weights come from a language model.', '',
         '## The primary test', '',
         'A scene counts only if all three people get the right item in both orders. Training uses 99,900 mixed-length queries per seed. Evaluation has 450 scenes with a new noun pair and a question shorter than every training question. All words are familiar. The same prompts are used for each seed. Each row below counts whole scenes.', '',
         '| Seed | Sentence | All earlier words | Difference in points | All 12 before and after owner exchange |',
         '|---|---:|---:|---:|---:|']
    for i,x in enumerate(pos):
        txt.append(line([x['seed'],x['scores']['brief3']['scenes'],groups['positive_all'][i]['scores']['brief3']['scenes'],
                    f'{100*differences[i]:+.2f}',x['swap']['all_twelve']]))
    txt.extend(['',f"The predeclared repeatability criterion was {'met' if success>=4 else 'missed'}. The predeclared benefit over unrestricted addresses was {'met' if improved>=4 and median_change>0 else 'missed'}.", '',
        '## What breaks?', '',
        'Medians over the same five seeds. Each condition has 450 scenes. Full and new ask about three people using familiar-length questions. Brief shortens the question. Four adds a person. The gap columns place the item six or seven words after its owner. The second gap-seven condition uses different verbs. Joined replaces a period with “and” while preserving word positions. Every column starting at Brief uses the same short question.', '',
        '| Model | Parameters | Full | New | Brief | Four | Gap 6 | Gap 7 | Gap 7 alt | Joined |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    columns=('full3','alternate3','brief3','brief4','gap6','gap7','gap7_alt','joined3')
    for arm in ARMS:
        txt.append(line([arm,f"{groups[arm][0]['parameters']:,}",*(med(arm,c) for c in columns)]))
    txt.extend(['','Positive and signed memories have identical sizes, norms and optimizer settings. The two bottom rows are independently trained two-layer decoders on the same examples. The decoder comparison changes several features at once. The memory supplies a strong cue about how to do the task, so direct comparisons of model size or training speed have limited scope.', '',
        '## Swap the people, keep the question', '',
        'Exchange only the first two names in the story. The queries stay fixed. Affected and unaffected both require the correct answer before and after the exchange. All 12 requires all six answers in each story. Individual is accuracy over the 2,700 original prompts. Other columns count complete original scenes at initialization, after removing query similarity or after removing learned word priority at inference. All entries are five-seed medians.', '',
        '| Model | Individual | Affected / 1,800 | Unaffected / 900 | All 12 | Untrained | No query | No priority |',
        '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for arm in ARMS:
        group=groups[arm]
        def stat(fn):
            return pct(median(fn(x) for x in group))
        txt.append(line([arm,stat(lambda r:r['scores']['brief3']['correct']/2700),
            stat(lambda r:r['swap']['both_changed']/1800),stat(lambda r:r['swap']['both_fixed']/900),
            stat(lambda r:r['swap']['all_twelve']/450),stat(lambda r:r['before']['scenes']/450),
            *(stat(lambda r:r[k]['scenes']/450) if arm in MEMORIES else '—' for k in ('blind','flat'))]))
    txt.extend(['','## First example in file order','',
            'The following examples use the first seed of the nonnegative sentence model. Predictions use the full vocabulary.', ''])
    for case in ('brief3','swap3'):
        rows=data['examples'][case]
        txt.extend(['> '+rows[0]['prompt'].replace(' .','.'), '',
                  'Expected **'+rows[0]['target']+'**. Predicted **'+pos[0]['example'][case][0]+'**.', ''])
    observed=[r for r in records if r['arm'].startswith('positive_')]
    assert all(r['operations'] and all(s['low']>=0 for s in r['operations'].values()) for r in observed)
    txt.extend(['## Checks and limits','',
        f"Forward checks found nonnegative floating tensor outputs on {2700*len(observed):,} short-query evaluations across the positive memory runs. This count repeats the same 2,700 prompts. Gradients and optimizer updates may have either sign. Total training time summed over the 40 one-thread runs was {sum(r['seconds'] for r in records)/60:.1f} minutes on the local CPU, excluding data preparation and scoring.",'',
        'A hard boundary can simplify the search. A lexical matching strategy can solve this benchmark. A clean answer after an owner swap does not establish a dedicated owner neuron. These experiments do not test dialogue, long-form writing or belief tracking.', '',
        '[Pre-run design](../../SCOPE.md) · [Data](../../SCOPE_DATA.md) · [Code](../../scope.py) · [All results and word preferences](summary.json)',''])
    tmp=OUT/'README.pending'
    tmp.write_text('\n'.join(txt))
    tmp.replace(OUT/'README.md')


if __name__=='__main__':
    render()
