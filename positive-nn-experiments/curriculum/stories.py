"""Select increasingly long passages from a pinned, public TinyStories V2 sample."""
import hashlib
import random
import re
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE / 'corpus_v1' / 'source'
HASHES = {'train':'ee33323648a22615957b478bec4960d27699f99b12120f523ebb5ff47f443809',
          'valid':'18fa5457c47104af2631ea26657f140118cf3d378b997fd43940f14d91e13af9'}
RESERVED = re.compile(r'\b(?:betty|sam|sugar)\b', re.I)
EXCLUDE = re.compile(r'\b(?:died|dead|death|kill\w*|gun\w*|knife|knives|shoot\w*|blood\w*|hate\w*|stupid|poison\w*|drunk|naked|rape\w*|suicide|cigarette\w*|bomb\w*)\b|https?://|\[|\]|\*\*|<|>', re.I)
TRANSLATE = str.maketrans({'“':'"', '”':'"', '‘':"'", '’':"'", '—':' - ', '–':' - ', '…':'...','‑':'-','\u00a0':' '})

def signature(text):
    return ' '.join(re.findall(r'[a-z0-9]+',text.lower()))

def fingerprint(text):
    return hashlib.sha256(signature(text).encode()).hexdigest()[:24]

def collect():
    pools = {'train': [], 'val': [], 'test': []}
    seen = set()
    for key, expected in HASHES.items():
        raw = (SOURCE / (key+'.txt')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f'Unexpected TinyStories bytes for {key}. Check revision in fetch.sh.')
        for idx, story in enumerate(raw.decode('utf-8',errors='ignore').split('<|endoftext|>')[:-1]):
            text = ' '.join(story.translate(TRANSLATE).split())
            if not text.isascii() or not 70 <= len(text.split()) <= 205:
                continue
            if RESERVED.search(text) or EXCLUDE.search(text) or text.count('"')%2:
                continue
            if not re.search(r'[.!?]"?$', text) or not text[0].isupper():
                continue
            # Keep a single version for each normalized opening. Never split a source
            # story between the fit and evaluation partitions, even when excerpted.
            opening = ' '.join(signature(text).split()[:18])
            if opening in seen: continue
            seen.add(opening)
            split = 'train' if key == 'train' else ('val' if idx%2 else 'test')
            pools[split].append((idx,text))
    for split, items in pools.items():
        random.Random('tiny-v1-'+split).shuffle(items)
    return pools

def passage(pool, stage):
    lo,hi = [(28,56),(52,86),(75,130),(100,195)][stage-1]
    while pool:
        idx, text = pool.pop()
        if stage < 3:
            # Use a contiguous opening with a closed quote and complete sentences.
            options = [text[:m.end()] for m in re.finditer(r'[.!?]"?(?= |$)',text[:660])]
            valid = [s for s in options if lo<=len(s.split())<=hi and s.count('"')%2==0]
            if not valid: continue
            text = valid[-1]
        elif not lo<=len(text.split())<=hi:
            continue
        return dict(task='passage' if stage < 3 else 'story', context=text, question='',
                    answer='', facts={'source_row':idx}, template='TinyStoriesV2-GPT4')
    raise RuntimeError('Source sample exhausted')
