"""Train-only lexical inventory and disjoint prose prefixes for the Phase 1 audit."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from curriculum import loader

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'runs' / 'phase1' / 'features'
V2 = ROOT.parent / 'corpus_v2' / 'data'
PROSE = ('stories', 'dialogue', 'creative')
FROZEN = OUT / 'lexicon.json'
# Human groups picked from a document-frequency listing of the training stories.
GROUPS = {
    'Animals': 'dog cat bird fish bear frog mouse rabbit',
    'Food': 'food cake apple dinner fruit cookies bread milk',
    'People': 'girl boy friend mom man dad lady sister',
    'Places': 'park house town forest garden yard store kitchen',
    'Body': 'hands face eyes head mouth nose legs hair',
    'Colors': 'red blue green yellow white pink brown black',
    'Feelings': 'happy sad scared excited surprised proud angry worried',
    'Motion': 'went ran walked jumped flew climbed swam hopped',
}
BOUNDARY = r"(?![\w'’\-])"
DRAW = 371405
PER_WORD = 32
WORDS = [w for group in GROUPS.values() for w in group.split()]
PATTERN = re.compile(' (' + '|'.join(WORDS) + ')' + BOUNDARY)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def data_hashes(root, pieces):
    manifest = json.loads((root / 'manifest.json').read_text())
    names = {f'{part}{ext}': manifest['parts'][part]['sha256'][ext]
             for part in pieces for ext in ('.bin', '.jsonl')}
    names['tokenizer.json'] = manifest['tokenizer']
    if any(sha(root / name) != digest for name, digest in names.items()):
        raise ValueError('Changed v2 data')
    return names


def prose(root, piece):
    if piece not in ('train_1', 'val_1', 'val_2', 'val_3', 'val_4'):
        raise ValueError('Expected wave 1 training or validation')
    split, number = piece.split('_')
    with (root / f'{piece}.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['split'] != split or row['stage'] != int(number):
                raise ValueError('Wrong data partition')
            if row['source'] in PROSE:
                if row['mode'] != 'lm':
                    raise ValueError('Expected prose')
                yield row


def lexicon(root=V2):
    """No validation labels, coverage, model scores or checkpoints are read here."""
    hashes = data_hashes(root, ['train_1'])
    tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))
    ids = [tokenizer.encode(' '+w).ids for w in WORDS]
    if len(WORDS) != 64 or len(set(WORDS)) != 64 or any(len(seq) != 1 for seq in ids):
        raise ValueError('Need 64 unique single-token words')
    if any(tokenizer.decode(code) != ' '+word for code, word in zip(ids, WORDS)):
        raise ValueError('Leading space token mismatch')
    counts, docs = Counter(), Counter()
    for row in prose(root, 'train_1'):
        counts.update(set(PATTERN.findall(row['text'])))
        docs[row['source']] += 1
    if min(counts[w] for w in WORDS) < PER_WORD:
        raise ValueError('Insufficient training documents')
    return dict(classes=list(GROUPS), words=WORDS, ids=[seq[0] for seq in ids],
                selection_documents=dict(docs), train_documents={w: counts[w] for w in WORDS},
                hashes=hashes, seed=DRAW, per_word=PER_WORD, boundary=PATTERN.pattern)


def freeze():
    inventory = lexicon()
    OUT.mkdir(parents=True, exist_ok=True)
    if FROZEN.exists():
        if json.loads(FROZEN.read_text()) != inventory:
            raise ValueError('Frozen lexicon changed')
    else:
        with FROZEN.open('x') as fp:
            json.dump(inventory, fp, indent=2)
            fp.write('\n')
    return sha(FROZEN)


if __name__ == '__main__':
    print(freeze())

LEXICON_SHA = 'eff536d592b04845cf9366df6394ffe49b79a94e9fef388fa45bd9d0f816fc2a'


def key(row):
    return hashlib.sha256(' '.join(row['text'].lower().split()).encode()).hexdigest()


def examples(root, pieces, lex, sample):
    """One first whole-word occurrence per document and word. Only scored positions count."""
    tok = Tokenizer.from_file(str(root / 'tokenizer.json'))
    by_word = defaultdict(list)
    doc_keys, doc_ids, families = set(), set(), set()
    source_docs = Counter()
    by_id = {}
    for piece in pieces:
        for row in prose(root, piece):
            if row['id'] in doc_ids:
                raise ValueError('Duplicate document id')
            doc_ids.add(row['id'])
            families.add(row['family'])
            doc_keys.add(key(row))
            source_docs[row['source']] += 1
            by_id[row['id']] = (piece, row)
            first = {}
            for match in PATTERN.finditer(row['text']):
                first.setdefault(match.group(1), match.span())
            for w, span in first.items():
                by_word[w].append((row['id'], span))
    counts = [len(by_word[w]) for w in WORDS]
    rng = np.random.default_rng(DRAW)
    requests = defaultdict(list)
    for i, w in enumerate(WORDS):
        chosen = rng.choice(counts[i], PER_WORD, replace=False) if sample else range(counts[i])
        for index in chosen:
            doc, span = by_word[w][index]
            requests[doc].append((i, span))
    arrays = {p: np.memmap(root/f'{p}.bin', mode='r', dtype='<u2') for p in pieces}
    rows = []
    for doc, request in requests.items():
        piece, row = by_id[doc]
        offset = row['offset']
        ids = arrays[piece][offset:offset+row['tokens']]
        encoded = tok.encode(row['text'])
        if encoded.ids + [loader.EOS] != ids.tolist():
            raise ValueError('Encoding differs from v2')
        positions = {span: i for i, span in enumerate(encoded.offsets)}
        wanted = {positions[span]: i for i, span in request}
        cursor = 0
        for x, y in loader.windows(ids, 'lm', 128):
            stop = cursor + int((y != loader.IGNORE).sum())
            for k, i in wanted.items():
                if cursor <= k < stop:
                    col = len(x) - stop + k
                    if y[col] != lex['ids'][i]:
                        raise ValueError('Expected a single whole-word target')
                    rows.append((x[:col+1].copy(), i))
            cursor = stop
    if len(rows) != sum(map(len, requests.values())):
        raise ValueError('Missing positions')
    coverage = dict(documents=len(doc_ids), sources=dict(source_docs), matched_documents=len(requests),
                    positions=len(rows), docs_by_word=counts)
    return sorted(rows, key=lambda row: len(row[0])), coverage, (doc_keys, doc_ids, families)


def dataset():
    if sha(FROZEN) != LEXICON_SHA or freeze() != LEXICON_SHA:
        raise ValueError('Unexpected lexical inventory')
    lex = json.loads(FROZEN.read_text())
    train, t, a = examples(V2, ['train_1'], lex, True)
    if t['docs_by_word'] != [lex['train_documents'][w] for w in WORDS]:
        raise ValueError('Incorrect training selection')
    parts = [f'val_{i}' for i in range(1, 5)]
    val_hashes = data_hashes(V2, parts)
    validation, v, b = examples(V2, parts, lex, False)
    if any(x & y for x, y in zip(a, b)):
        raise ValueError('Train and validation share document text, id or family')
    if not all(sum(v['docs_by_word'][8*i+k:8*i+8:2]) for i in range(8) for k in range(2)):
        raise ValueError('No documents for an entire category fold')
    return train, validation, dict(lexicon=lex, lexicon_sha256=LEXICON_SHA, train=t,
                                   validation=v, validation_hashes=val_hashes)
