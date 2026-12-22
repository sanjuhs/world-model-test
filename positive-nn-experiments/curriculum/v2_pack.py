"""Pack whole examples into four mixed difficulty waves using the frozen v1 tokenizer."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import numpy as np
from tokenizers import Tokenizer
from .loader import DATA,EOS,windows,IGNORE
os.environ['TOKENIZERS_PARALLELISM']='false'

ROOT=DATA.parents[1]/'corpus_v2'
DEST=ROOT/'data'
SOURCES=ROOT/'sources'
QUOTA=dict(stories=16,dialogue=8,creative=2,grounded=4,math=3,social=3,comprehension=4)
TOKENIZER=DATA/'tokenizer.json'
PAIRED=('social','comprehension')
SEED=120311
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def normalized(t):
    return hashlib.sha256(' '.join(re.findall(r'\w+',t.casefold())).encode()).digest()
def v1_keys():
    found=set()
    for subset in ['train','test','val']:
        for stage in range(1,5):
            with (DATA/f'{subset}_{stage}.jsonl').open() as f:
                for entry in f:
                    r=json.loads(entry)
                    found.add(normalized(r['text']))
    return found
def dump(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def length(group):
    return sum(len(rec[1])//2 for rec in group)
def choose(groups,quota,rng):
    """Keep entire families. 40% are randomly interleaved across difficulty levels."""
    rng.shuffle(groups)
    picked=[]
    total=0
    for group in groups:
        if total>=quota: break
        picked.append(group)
        total+=length(group)
    if total<quota: raise ValueError(f'Only {total} available, need {quota}')
    picked.sort(key=lambda group:group[0][0])
    keyed=[]
    count=0
    for group in picked:
        rank=count/total
        keyed.append((rng.random() if rng.random()<.40 else rank,group))
        count+=length(group)
    mass=0
    for _,group in sorted(keyed,key=lambda x:x[0]):
        stage=min(4,1+4*mass//total)
        mass+=length(group)
        yield stage,group

def prepare(tmp):
    tok=Tokenizer.from_file(str(TOKENIZER))
    assert tok.get_vocab_size()==4096
    rng=random.Random(SEED)
    seen=v1_keys()
    ids=set()
    family_split={}
    parts=defaultdict(list)
    report=dict(seed=SEED,origin_manifest=sha(DATA/'manifest.json'),tokenizer=sha(TOKENIZER),
                sources={},parts={},skipped={},script=sha(Path(__file__)))
    for source,millions in QUOTA.items():
        for subset in ('val','train'):
            fname=SOURCES/f'{source}.{subset}.jsonl'
            report['sources'][fname.name]=sha(fname)
            grouped=defaultdict(list)
            excluded=set()
            with fname.open('rb') as f:
                for line in f:
                    r=json.loads(line)
                    stage=int(r['stage'])
                    assert 1<=stage<=4 and r['source']==source and r['id'] and r['family']
                    family=source+'/'+r['family']
                    unit=family if source in PAIRED else r['id']
                    k=normalized(r['text'])
                    if k in seen:
                        excluded.add(unit)
                        continue
                    seen.add(k)
                    assert r['id'] not in ids
                    ids.add(r['id'])
                    if family_split.setdefault(family,subset)!=subset: raise ValueError(family)
                    tokens=tok.encode(r['text']).ids
                    if not tokens or min(tokens)<4 or max(tokens)>=4096:
                        raise ValueError(f"Unrecognized token in {r['id']}")
                    tokens.append(EOS)
                    if len(tokens)>512 or (source in PAIRED and len(tokens)>128):
                        raise ValueError(f"Record length {source} {len(tokens)}")
                    if source in PAIRED and 'prompt' in r:
                        assert r['text']==r['prompt']+r['answer']
                    grouped[unit].append((stage,np.array(tokens,dtype='<u2').tobytes(),line))
            assert report['sources'][fname.name]==sha(fname)
            report['skipped'][fname.name]=len(excluded)
            groups=[v for k,v in grouped.items() if k not in excluded]
            if source in PAIRED:
                for group in groups:
                    assert len({s for s,_,_ in group})==1
            if subset=='train':
                for stage,group in choose(groups,millions*1_000_000,rng):
                    parts[f'train_{stage}'].extend(group)
            else:
                # Reserve disjoint families within each source. Rows are never recycled.
                families=sorted({json.loads(g[0][2])['family'] for g in groups})
                rng.shuffle(families)
                reserved=set(families[::2])
                for group in groups:
                    split='test' if json.loads(group[0][2])['family'] in reserved else 'val'
                    parts[f'{split}_{group[0][0]}'].extend(group)
            print(source,subset,'usable targets',sum(length(g) for g in groups),'dropped groups',len(excluded),flush=True)
    for part,rows in sorted(parts.items()):
        split,idx=part.split('_')
        rng.shuffle(rows)
        totals=Counter()
        lessons=Counter()
        offset=0
        with (tmp/(part+'.bin')).open('wb') as b, (tmp/(part+'.jsonl')).open('w') as index:
            for lesson,buffer,line in rows:
                row=json.loads(line)
                size=len(buffer)//2
                b.write(buffer)
                mode='qa' if row['source'] in PAIRED or '\nQ:' in row['text'] else 'lm'
                assert mode=='lm' or size<=128
                if 'lesson' in row:
                    row['source_lesson']=row['lesson']
                row.update(stage=int(idx),lesson=lesson,split=split,offset=offset,tokens=size,mode=mode)
                index.write(dump(row)+'\n')
                offset+=size
                totals[row['source']]+=size
                lessons[lesson]+=size
        report['parts'][part]=dict(tokens=offset,examples=len(rows),source_tokens=dict(totals),
            difficulty_tokens=dict(lessons),sha256={ext:sha(tmp/(part+ext)) for ext in ['.bin','.jsonl']})
    shutil.copyfile(TOKENIZER,tmp/'tokenizer.json')
    (tmp/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')

def verify(where=DEST,full=False):
    manifest=json.loads((where/'manifest.json').read_text())
    assert sha(TOKENIZER)==sha(where/'tokenizer.json')==manifest['tokenizer']
    assert sha(DATA/'manifest.json')==manifest['origin_manifest']
    for path,h in manifest['sources'].items():
        assert sha(SOURCES/path)==h
    family_owner={}
    totals=Counter()
    split_tokens=Counter()
    seen=v1_keys() if full else set()
    tok=Tokenizer.from_file(str(TOKENIZER))
    assert len(manifest['parts'])==12
    for part,note in sorted(manifest['parts'].items()):
        for ext,h in note['sha256'].items():
            assert sha(where/(part+ext))==h
        split,stage=part.split('_')
        buf=np.memmap(where/(part+'.bin'),mode='r',dtype='<u2')
        offset=0
        count=Counter()
        with (where/(part+'.jsonl')).open() as stream:
            for no,line in enumerate(stream,1):
                r=json.loads(line)
                assert (r['offset'],r['stage'],r['split'])==(offset,int(stage),split)
                family=(r['source'],r['family'])
                assert family_owner.setdefault(family,split)==split
                ids=buf[offset:offset+r['tokens']]
                assert ids[-1]==EOS
                if full:
                    h=normalized(r['text'])
                    assert h not in seen
                    seen.add(h)
                    assert tok.encode(r['text']).ids+[EOS]==ids.tolist()
                if full or no%100==1:
                    t=np.concatenate([y[y!=IGNORE] for _,y in windows(ids,r['mode'],128)])
                    assert np.array_equal(t,ids)
                offset+=len(ids)
                count[r['source']]+=len(ids)
        assert len(buf)==offset==note['tokens'] and no==note['examples'] and count==note['source_tokens']
        if split=='train':
            totals.update(count)
        split_tokens[split]+=offset
    for source,millions in QUOTA.items():
        assert millions*1e6<=totals[source]<millions*1e6+4096
    print('Verified',dict(totals),dict(split_tokens),flush=True)
    return manifest

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    if args.verify:
        verify(full=args.full)
        return
    if DEST.exists(): raise FileExistsError('Packed set already exists. Use --verify.')
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='packing-') as folder:
        tmp=Path(folder)/'data'
        tmp.mkdir()
        prepare(tmp)
        verify(tmp,args.full)
        tmp.rename(DEST)

if __name__=='__main__': main()
