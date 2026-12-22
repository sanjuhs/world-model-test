"""Select complete documents from a pinned TinyStories GPT-4 V2 release.

Run from the repository root with .venv/bin/python -B -m curriculum.v2_stories.
Use --verify for a read-only audit against the cached ranges and the v1 corpus.
No model calls. Content edits are limited to whitespace and typography.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
from tokenizers import Tokenizer
from . import stories as v1

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'corpus_v1'
CACHE = ROOT / 'corpus_v2' / 'cache'
DEST = ROOT / 'corpus_v2' / 'sources'
TOKENIZER = OLD / 'data' / 'tokenizer.json'
REVISION = 'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64'
URL = ('https://huggingface.co/datasets/roneneldan/TinyStories/resolve/'
       + REVISION + '/TinyStoriesV2-GPT4-{}.txt')
START = {'train': 64_000_000, 'valid': 8_000_000}
TOTAL = {'train': 2_227_753_162, 'valid': 22_502_601}
CHUNK = 32_000_000
MARK = b'<|endoftext|>'
CAP = 512
GOALS = {'train': {'stories': 16_400_000, 'dialogue': 8_200_000, 'creative': 2_050_000},
         'val': {'stories': 120_000, 'dialogue': 120_000, 'creative': 30_000}}
WORD = re.compile('[a-z0-9]+')
BAD = re.compile(
    r'\b(?:betty|sam|sugar|died|dying|dead|death|kill\w*|gun\w*|knife|knives|shoot\w*|shot|'
    r'blood\w*|hate\w*|stupid|idiot\w*|poison\w*|drunk|naked|rape\w*|suicide|cigarette\w*|'
    r'bomb\w*|kidnap\w*|abduct\w*|drown\w*|stranger\w*|weapon\w*|bullet\w*|attack\w*|'
    r'violence|violent|corpse|murder\w*|stab\w*|chok\w*|bleed\w*|grave\w*|funeral\w*|'
    r'spank\w*|sex\w*|terrori\w*|explod\w*|burn\w*|fire\w*|crash\w*|car accident|tragedy|'
    r'evil|wicked|scream\w*|punish\w*|dangerous|chatgpt|prompt|instructions|language model|'
    r'chapter|copyright|continued|cliffhanger|story title|end of (?:text|story))\b|'
    r'https?://|www\.|[\[\]{}<>#*_=/\\]|\.{3}|[?!]{3}|\d', re.I)
UNRESOLVED = re.compile(r'\b(?:sad|hurt|lost|afraid|scared|terrified|cried|crying|alone|'
                        r'angry|missing|pain|never came back|never saw|unhappy|trapped)\b', re.I)
CUE = {
    'simile': re.compile(r'\bas [a-z]+ as (?:an?|the) |\b(?:looked|shone|sparkled|glowed|'
                         r'felt|sounded|moved|ran|flew|danced|shimmered|floated|shined) '
                         r'(?:just )?like (?:an?|the) ', re.I),
    'fantasy': re.compile(r'\b(?:dragons?|fairy|fairies|wizards?|mermaids?|unicorns?|genie|'
                          r'magic(?:al(?:ly)?)?|elves|elf|enchanted|cast a spell|'
                          r'wish(?:es)? (?:came|come|would come) true|talking (?:tree|dog|cat))\b', re.I),
}
SPEECH = re.compile(r"\b(?:said|asked|answered|replied|told|whispered|shouted|called|"
                    r"yelled|cried|exclaimed|responded|added)\b(?: [a-z']+){0,4}[,:]?$", re.I)
ACTOR = re.compile(r"^(?:(?:Then|But|And|So|Soon|Now|Suddenly|Just then)[, ]+)?"
                   r"(?:(?:[Aa]n?|[Tt]he|[Hh]is|[Hh]er|[Tt]heir|[A-Z][a-z]+'s) "
                   r"(?:(?:little|small|old|young|big|kind|other|nice|wise|happy|good|best) )?"
                   r"([A-Za-z]+)|([A-Z][a-z]+))\b")
ROLES = set(('mother father mom dad mum mommy daddy grandma grandpa grandmother grandfather '
             'sister brother aunt uncle boy girl man woman child lady teacher friend baby kid '
             'farmer doctor king queen princess prince fairy wizard dog cat bird fish bear fox '
             'duck frog rabbit bunny mouse squirrel cow horse lion monkey pig turtle elephant '
             'owl bee butterfly dragon sun tree flower puppy kitten robot duckling').split())
ALIASES = dict(mother='mom', mommy='mom', mum='mom', father='dad', daddy='dad',
               grandmother='grandma', grandfather='grandpa', bunny='rabbit',
               puppy='dog', kitten='cat', lady='woman', kid='child')
SKIP_NAMES = set(('the an and after soon when but next so now then just one once at as with his '
                  'her that they there this later suddenly first all finally everyone their '
                  'it she he we yes no another before on what how while in from because').split())
PARENTS = set('mom dad grandma grandpa aunt uncle'.split())
QUOTES = re.compile(r'"([^"]+)"')
END = re.compile(r'[.!?]"?$')
STOPS = re.compile(r'[.!?]"?(?: |$)')
REPEAT = re.compile(r'\b([a-z]+)(?: \1){2,}\b', re.I)


def _speaker(fragment):
    fragment = re.split(r'[.?!]', fragment.strip())[-1].strip()
    if not fragment or len(fragment) > 125 or not SPEECH.search(fragment):
        return None
    m = ACTOR.match(fragment)
    if not m:
        return None
    role, proper = m.groups()
    label = (role or proper).lower()
    if label in ROLES:
        return 'role', ALIASES.get(label, label)
    if proper and label in ('he', 'she'):
        return 'pronoun', label
    if proper and label not in SKIP_NAMES and not fragment[m.end():].startswith("'s"):
        return 'name', label
    return None


def dialogue(text):
    """Require consecutive direct speech, two attributions and a change of speaker."""
    prev = None
    end = 0
    for quote in QUOTES.finditer(text):
        bridge = text[end:quote.start()]
        end = quote.end()
        line = quote[1].strip()
        who = _speaker(bridge)
        if not who or len(line.split()) < 2 or line[-1] not in '.!,?' or not line[0].isupper():
            prev = None
            continue
        if prev and len(bridge.split()) <= 24:
            old, prior = prev
            if (old[1] != who[1] and (old[0] == who[0] or
                    ('pronoun' not in (old[0], who[0]) and
                     (old[1] in PARENTS or who[1] in PARENTS)))
                    and prior != line and len(prior.split()) + len(line.split()) >= 8):
                return old[1], who[1]
        prev = who, line
    return None


def classify(text):
    """A document can be selected for one stream only."""
    if not text or len(text) < 250 or not text[0].isupper() or not text.isascii() or not END.search(text):
        return None, 'format'
    if text.count('"') % 2 or '""' in text or BAD.search(text):
        return None, 'excluded'
    if UNRESOLVED.search(text[-115:]):
        return None, 'ending'
    words = text.split()
    if len(words) < 70 or len(STOPS.findall(text)) < 5 or REPEAT.search(text):
        return None, 'structure'
    if max(map(len, words)) > 22 or len(set(words)) < len(words)*.225:
        return None, 'repetition'
    cue = next((k for k, pat in CUE.items() if pat.search(text)), None)
    if cue:
        return 'creative', cue
    if text.count('"') >= 4:
        change = dialogue(text)
        return ('dialogue', change) if change else (None, 'unverified_dialogue')
    return 'stories', None


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def clean(raw):
    return ' '.join(raw.decode('utf-8').translate(v1.TRANSLATE).split())


def identity(text):
    tokens = WORD.findall(text.lower())
    return sha(' '.join(tokens).encode())[:24], sha(' '.join(tokens[:18]).encode())[:24]


def fetch(part, start):
    """Pin both the byte range and revision. Never download the whole archive."""
    dest = CACHE / f'ts.{part}.{start}'
    last = min(start+CHUNK, TOTAL[part])-1
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix+'.part')
        headers = subprocess.check_output([
            'curl', '--silent', '--show-error', '--location', '--fail', '--retry', '4',
            '--range', f'{start}-{last}', '--max-filesize', str(CHUNK), '-D', '-',
            '--output', str(tmp), URL.format(part)])
        expected = f'content-range: bytes {start}-{last}/{TOTAL[part]}'.encode()
        if expected not in headers.lower().splitlines() or tmp.stat().st_size != last-start+1:
            raise ValueError(f'Unexpected range for {part} at {start}')
        tmp.replace(dest)
    raw = dest.read_bytes()
    if len(raw) != last-start+1:
        raise ValueError(f'Incomplete {dest}')
    return raw


def documents(part, log):
    """Discard the first partial story and carry incomplete records across chunks."""
    carry = b''
    offset = START[part]
    skip = True
    for pos in range(START[part], TOTAL[part], CHUNK):
        raw = fetch(part, pos)
        log.append(dict(part=part, start=pos, size=len(raw), sha256=sha(raw)))
        raw = carry + raw
        cursor = 0
        while True:
            end = raw.find(MARK, cursor)
            if end < 0:
                break
            if not skip:
                yield offset+cursor, raw[cursor:end]
            skip = False
            cursor = end + len(MARK)
        offset += cursor
        carry = raw[cursor:]


def prior_keys():
    """Cover the whole v1 corpus and the source documents behind short excerpts."""
    ids, families, hashes = set(), set(), {}
    for part, expected in v1.HASHES.items():
        raw = (OLD/'source'/f'{part}.txt').read_bytes()
        if sha(raw) != expected:
            raise ValueError(f'v1 source mismatch for {part}')
        hashes[f'source/{part}.txt'] = expected
        for story in raw.split(MARK)[:-1]:
            ident, family = identity(clean(story))
            ids.add(ident)
            families.add(family)
    for path in sorted(OLD.rglob('*.jsonl')):
        hashes[str(path.relative_to(OLD))] = sha(path.read_bytes())
        with path.open() as stream:
            for r in map(json.loads, stream):
                if 'id' in r:
                    ids.add(str(r['id']))
                for t in {r.get('text', ''), r.get('context', '')}:
                    if isinstance(t, str) and len(t) >= 100:
                        ident, family = identity(t)
                        ids.add(ident)
                        families.add(family)
    return ids, families, hashes


def serialize(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), sort_keys=True)


def difficulty(text):
    """Joint proxy for sentence and document length, with a small vocabulary term."""
    words = text.split()
    clauses = max(1, len(STOPS.findall(text)))
    return round(len(words) + 4*len(words)/clauses + .3*len(set(words)), 4)


def lengths(hist):
    count = sum(hist.values())
    tokens = sum(n*k for n,k in hist.items())
    output = dict(documents=count, tokens_with_eos=tokens)
    output['fit'] = {}
    for cap in (128, 256, 512, 1024, 2048):
        fit = sum(k for n,k in hist.items() if n<=cap)
        mass = sum(n*k for n,k in hist.items() if n<=cap)
        output['fit'][str(cap)] = dict(documents=fit, document_share=fit/count,
                                       tokens=mass, token_share=mass/tokens)
    return output


def save_rows(rows, source, split):
    rows.sort(key=lambda r: (difficulty(r['text']),r['id']))
    total = sum(r['text_tokens'] for r in rows)
    step = 0
    for row in rows:
        row['stage'] = 1 + sum(step >= total*p for p in (.1,.3,.6))
        step += row['text_tokens']
    random.Random('v2-stories/'+source+'/'+split).shuffle(rows)
    out = DEST / f'{source}.{split}.jsonl'
    tmp = out.with_suffix('.jsonl.part')
    with tmp.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(serialize(row)+'\n')
    tmp.replace(out)
    return out


def record(text, part, offset, size, uid, family, n, source, cue):
    row = dict(text=text, id=uid, family=family, source=source, text_tokens=n,
               origin=part, byte_start=offset, byte_length=size)
    if source == 'dialogue':
        row['speaker_cues'] = list(cue)
    if source == 'creative':
        row['creative_cue'] = cue
    return row


def summarize(rows, path):
    by_stage = {str(i): Counter() for i in range(1,5)}
    cues = Counter()
    for r in rows:
        by_stage[str(r['stage'])].update(documents=1,tokens=r['text_tokens'],words=len(r['text'].split()))
        if 'creative_cue' in r:
            cues[r['creative_cue']] += 1
        if 'speaker_cues' in r:
            cues['two_or_more_attributed_turns'] += 1
    return dict(sha256=sha(path.read_bytes()), documents=len(rows),
                raw_tokens=sum(r['text_tokens'] for r in rows), stages=by_stage, cues=cues,
                lengths=lengths(Counter(r['text_tokens']+1 for r in rows)))


def collect(part, tok, ids, families, audit):
    split = 'train' if part=='train' else 'val'
    todo = dict(GOALS[split])
    chosen = {name:[] for name in todo}
    available = {name:Counter() for name in todo}
    seen, rejected = Counter(), Counter()
    n = 0
    for n, (offset, raw) in enumerate(documents(part, audit['ranges']), 1):
        if n % 25000 == 0:
            print(part, n, 'remaining raw tokens', dict(todo), flush=True)
        text = clean(raw)
        source, cue = classify(text)
        if not source:
            rejected[cue] += 1
            continue
        if source not in todo:
            rejected['already_filled'] += 1
            continue
        uid, family = identity(text)
        if uid in ids or family in families:
            rejected['duplicate_or_opening'] += 1
            continue
        k = len(tok.encode(text, add_special_tokens=False).ids)
        available[source][k+1] += 1
        if k+1 > CAP:
            rejected['over_cap'] += 1
            continue
        ids.add(uid)
        families.add(family)
        chosen[source].append(record(text,part,offset,len(raw),uid,family,k,source,cue))
        todo[source] -= k
        if todo[source] <= 0:
            del todo[source]
            seen[source] = n
            out = save_rows(chosen[source], source, split)
            summary = summarize(chosen[source], out)
            audit['files'][out.name] = summary
            print('saved',out.name,summary['documents'],summary['raw_tokens'],flush=True)
            chosen[source].clear()
            if not todo:
                break
    if todo:
        raise ValueError(f'Insufficient material for {split} {todo}')
    audit['selection'][split] = dict(total_scanned=n, rejected=rejected,
                                    scanned_until_goal=seen,
                                    eligible_before_cap={k:lengths(v) for k,v in available.items()})


def build():
    CACHE.mkdir(parents=True, exist_ok=True)
    DEST.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOKENIZER))
    ids, families, hashes = prior_keys()
    print('Prior IDs and openings',len(ids),len(families),flush=True)
    audit = dict(revision=REVISION, source_url={k:URL.format(k) for k in START},
                 tokenizer_sha256=sha(TOKENIZER.read_bytes()), v1_inputs=hashes,
                 cap_with_eos=CAP, goals=GOALS, selection={}, ranges=[], files={},
                 generator_sha256=sha(Path(__file__).read_bytes()))
    for part in ('valid','train'):
        collect(part, tok, ids, families, audit)
    audit['notes'] = [
        'Published TinyStories V2 GPT-4 synthetic documents. No new text generation or templates.',
        'Each byte range starts after the v1 source sample. Only complete delimiter-bounded documents are eligible.',
        'byte_start and byte_length address the exact UTF-8 bytes between delimiters, before typography and whitespace normalization.',
        'The id and family are SHA-256 hex prefixes of 24 digits, for all lowercased alphanumeric words and the first 18 respectively.',
        'All v1 JSONL text and context longer than 99 characters, recorded IDs, and all complete raw v1 source documents are excluded by these keys.',
        'Validation from official valid, then training from official train. Unique content and opening across sources and splits.',
        'Quality screens are heuristic. They do not establish factual accuracy, age suitability, distinct plots or perfect speaker resolution.',
        'Creative requires a simile or fantasy cue. Dialogue requires two consecutive direct quotes, distinct attribution cues and at least eight combined quoted words. Stories contain at most one double-quoted span.',
        'Eligible length summaries precede the 512-token cap, including EOS. They cover candidates encountered before each source reached its goal. Overlong candidates are never added to the seen set.',
        'Raw token totals exclude EOS. Stage cutoffs are cumulative raw-token fractions 10/30/60% in ascending difficulty, separately per source and split.']
    path = DEST/'stories.audit.json'
    path.write_text(json.dumps(audit,indent=2,sort_keys=True)+'\n')


def verify():
    """Re-read saved documents, check exact source slices and reconstruct counts."""
    manifest = DEST/'stories.audit.json'
    audit = json.loads(manifest.read_text())

    def check(condition, label):
        if not condition:
            raise ValueError(label)

    check(audit['revision'] == REVISION and audit['goals'] == GOALS, 'Source version or goals')
    check(audit['tokenizer_sha256'] == sha(TOKENIZER.read_bytes()), 'Tokenizer hash')
    tok = Tokenizer.from_file(str(TOKENIZER))
    ids, families, hashes = prior_keys()
    check(audit['v1_inputs'] == hashes, 'Previous corpus hashes')
    for r in audit['ranges']:
        file = CACHE / f"ts.{r['part']}.{r['start']}"
        check(file.is_file() and file.stat().st_size == r['size'] and
              sha(file.read_bytes()) == r['sha256'], f'Cached byte range {file.name}')
    observed = {'train':{}, 'valid':{}}
    report = {}
    for split, goals in GOALS.items():
        part = 'valid' if split == 'val' else 'train'
        for source, minimum in goals.items():
            path = DEST/f'{source}.{split}.jsonl'
            saved = audit['files'][path.name]
            with path.open(encoding='utf-8') as stream:
                rows = list(map(json.loads, stream))
            check(summarize(rows, path) == saved, f'Counts or hash changed for {path.name}')
            check(saved['raw_tokens'] >= minimum, f'Insufficient tokens in {path.name}')
            stages = {i: [] for i in range(1,5)}
            for row in rows:
                text = row['text']
                uid, family = identity(text)
                check(uid not in ids and family not in families, f'Overlap {uid}')
                ids.add(uid)
                families.add(family)
                encoded = tok.encode(text, add_special_tokens=False).ids
                check(len(encoded)+1 <= CAP and min(encoded) > 3 and tok.decode(encoded) == text,
                      f'Invalid token stream {uid}')
                offset, size = row['byte_start'], row['byte_length']
                expected, cue = classify(text)
                check(expected == source and offset not in observed[part], f'Source {uid}')
                stages[row['stage']].append(difficulty(text))
                check(row == dict(record(text,part,offset,size,uid,family,len(encoded),source,cue),
                                  stage=row['stage']), f'Provenance or tokens {uid}')
                observed[part][offset] = size, sha(text.encode())
            check(all(max(stages[i]) <= min(stages[i+1]) for i in range(1,4)), 'Difficulty order')
            report[path.name] = dict(documents=len(rows), raw_tokens=saved['raw_tokens'],
                difficulty_ranges={str(i):[min(v),max(v)] for i,v in stages.items()})
            print('verified', path.name, len(rows), flush=True)
            del rows
    # Reconstruct entire records, including across HTTP chunk boundaries.
    for part, wanted in observed.items():
        used = []
        for offset, raw in documents(part, used):
            if offset in wanted:
                check((len(raw), sha(clean(raw).encode())) == wanted.pop(offset),
                      f'Wrong or partial source {part} {offset}')
                if not wanted:
                    break
        check(not wanted and used == [r for r in audit['ranges'] if r['part']==part],
              f'Cached provenance mismatch {part}')
    return dict(status='passed', audit_sha256=sha(manifest.read_bytes()),
                verifier_sha256=sha(Path(__file__).read_bytes()), files=report,
                checks=['source range and input hashes', 'whole delimiter-bounded source records',
                        'unique normalized documents and first 18 words against v1 and all six outputs',
                        'UTF-8 tokenizer round trip, token counts, no specials, cap with EOS',
                        'quality filters, dialogue attribution cues, creative cues and stage ordering'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='Only check an existing selection')
    args = parser.parse_args()
    if not args.verify:
        build()
    result = verify()
    if not args.verify:
        (DEST/'stories.verified.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
