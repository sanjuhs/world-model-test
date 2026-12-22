"""Write a corpus guide with unedited training examples and measured length coverage."""
from collections import Counter
import json
from .v2_pack import ROOT, DEST, QUOTA
def main():
    m=json.loads((DEST/'manifest.json').read_text())
    totals=Counter()
    lens=Counter()
    rows=Counter()
    previews={}
    seen=Counter()
    cols=['stories','dialogue','creative']
    notes=['# A second reading curriculum','',
      'The four new waves contain **40,000,366 training targets** in **430,588 records**. The same 4,096-token vocabulary is used throughout. Combined with the first 10,001,748 training targets, one pass over both corpora gives **50,002,114**. The counts include one end marker per record. Replayed tokens and overlapping input context are excluded.','',
      '## Learning progression','',
      'A wave covers about ten million targets. Each includes all seven sources, along with all four difficulty levels. Within each source we ordered examples by difficulty, gave 40% of the groups a random rank, divided the resulting stream into four waves by target count, then shuffled within each wave. The difficulty labels describe the curriculum. They are not estimates of a child’s developmental age.','',
      '| Wave | Examples | Targets | Introductory | Intermediate | Linked facts | Advanced |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for stage in range(1,5):
        d=m['parts'][f'train_{stage}']
        totals.update(d['source_tokens'])
        share=' | '.join(f"{d['difficulty_tokens'][str(i)]/d['tokens']:.1%}" for i in range(1,5))
        notes.append(f"| [{stage}](data/train_{stage}.jsonl) | {d['examples']:,} | {d['tokens']:,} | {share} |")
        with (DEST/f'train_{stage}.jsonl').open() as f:
            for item in f:
                r=json.loads(item)
                source=r['source']
                rows[source]+=1
                if source in cols:
                    for limit in [128,256,512]:
                        if r['tokens']<=limit: lens[limit]+=1
                n=seen[source]
                if n==0: previews[source]=r
                if source=='social' and r['task']=='statement':
                    if 'quartet' not in previews: previews['quartet']=[r]
                    elif previews['quartet'][0]['family']==r['family']: previews['quartet'].append(r)
                seen[source]+=1
    assert sum(totals.values())==40000366 and sum(rows.values())==430588
    notes+=['','## Where the text comes from','',
     'The story, dialogue and creative streams contain complete, separate [TinyStories V2 GPT-4 documents](https://huggingface.co/datasets/roneneldan/TinyStories) from pinned source ranges. They are synthetic prose. Dialogue selection requires evidence of multiple speakers. Creative selection uses simile or fantasy cues. The other sources use code and hand-authored examples. Each paired comprehension and social scene has counterfactual variants. No model-generated planning text was added.','',
     '| Source | Examples | Targets |','|---|---:|---:|']
    for source in QUOTA: notes.append(f'| {source} | {rows[source]:,} | {totals[source]:,} |')
    n=sum(rows[s] for s in cols)
    notes+=['','## Context length','',
       f'Of {n:,} selected story documents, {lens[128]/n:.1%} fit in 128 tokens and {lens[256]/n:.1%} fit in 256. The selection caps documents at 512. Shorter windows score every target once using overlap. Only the earlier context is lost. See the [pre-cap distribution](sources/stories.audit.json) for selection effects.','',
       '## Quality checks','',
       'The new validation set contains 218,669 targets. A further 211,793 are reserved for a later test. The packer keeps families together by source, rejects repeated normalized full texts across both versions and checks every target against its original tokenizer encoding. It also reconstructs the target stream from the overlapping 128-token windows. This allows related plots and shared wording. Human review of every record has not occurred.','',
       '[Manifest and hashes](data/manifest.json) · [Source verification](sources/stories.verified.json) · [Packing and verification](../curriculum/v2_pack.py)','',
       '## Exact examples from the training set','',
       'The first record of each source in wave one is reproduced below.']
    for source in QUOTA:
        r=previews[source]
        notes.extend(['',f'### {source.capitalize()} · {r["id"]}','','> '+r['text'].replace('\n','\n> ')])
    assert len(previews['quartet'])==4
    notes+=['','### One full belief and intention family','',
       'The four passages have identical word counts. Tracking whose belief is stated changes the label. These are controlled examples with explicitly supplied facts.']
    for r in previews['quartet']: notes.extend(['','> '+r['text'].replace('\n','\n> ')])
    (ROOT/'README.md').write_text('\n'.join(notes)+'\n')
if __name__=='__main__': main()
