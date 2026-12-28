"""Real natural-English streaming corpus builder for Track 11.

Constructs document-partitioned `train` / `val` / `test` uint16 token shards
(ByteLevel BPE, vocab=32768 trained on training documents or supplied explicitly) using
deterministic document-level SHA-256 hashing (`<96` train, `96-97` val, `98-99`
test, except for official GSM8K splits) across 6 real-English slices:
  1. stage1_easy        : roneneldan/TinyStories
  2. general_edu        : HuggingFaceFW/fineweb-edu (target-domain keywords filtered out)
  3. domain_medicine    : real medical/pharmacology text (FineWeb-Edu filtered)
  4. domain_aerospace   : real aviation/aerospace/rocketry text (replaces synthetic drones)
  5. domain_astrophysics: real astronomy/astrophysics control domain
  6. stage3_reasoning   : openai/gsm8k + high-signal STEM/math FineWeb-Edu prose

Usage:
  python3 -B -u -m curriculum.real_corpus --tier smoke
  python3 -B -u -m curriculum.real_corpus --tier 50m
  python3 -B -u -m curriculum.real_corpus --tier 125m
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from contextlib import ExitStack
import tempfile
import shutil

import tokenizers
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

# Revisions used for new builds. Earlier manifests omitted the source revisions.
REVISIONS = {
    'roneneldan/TinyStories': 'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64',
    'HuggingFaceFW/fineweb-edu': '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9',
    'openai/gsm8k': '740312add88f781978c0658806c59bc2815b9866',
}
OUT_ROOT = Path(__file__).resolve().parent / 'real_corpus'
VOCAB_SIZE = 32768
SPECIAL_TOKENS = ['<|pad|>', '<|bos|>', '<|eos|>', '<|unk|>']

TIER_TARGETS_TRAIN_TOKS = {
    'smoke': {
        'stage1_easy': 22_000_000,
        'general_edu': 55_000_000,
        'domain_medicine': 10_000_000,
        'domain_aerospace': 10_000_000,
        'domain_astrophysics': 10_000_000,
        'stage3_reasoning': 13_000_000,
    },
    'med250': {
        'stage1_easy': 40_000_000,
        'general_edu': 140_000_000,
        'domain_medicine': 22_000_000,
        'domain_aerospace': 22_000_000,
        'domain_astrophysics': 16_000_000,
        'stage3_reasoning': 18_000_000,
    },
    '50m': {
        'stage1_easy': 150_000_000,
        'general_edu': 550_000_000,
        'domain_medicine': 75_000_000,
        'domain_aerospace': 75_000_000,
        'domain_astrophysics': 75_000_000,
        'stage3_reasoning': 75_000_000,
    },
    '125m': {
        'stage1_easy': 250_000_000,
        'general_edu': 1_450_000_000,
        'domain_medicine': 200_000_000,
        'domain_aerospace': 200_000_000,
        'domain_astrophysics': 200_000_000,
        'stage3_reasoning': 200_000_000,
    },
}

MED_RE = re.compile(
    r'\b(patient|patients|clinical|diagnosis|symptom|symptoms|disease|syndrome|'
    r'treatment|therapy|antibiotic|vaccine|pharmacology|dosage|prescription|'
    r'surgery|surgical|tumor|carcinoma|diabetes|hypertension|cardiac|infection|'
    r'pathogen|immunology|medication|physician|hospitalized|prognosis|biopsy)\b',
    re.IGNORECASE,
)
AERO_RE = re.compile(
    r'\b(aircraft|aerospace|aviation|aerodynamic|aerodynamics|propulsion|'
    r'fuselage|airfoil|turbofan|turbojet|thruster|spacecraft|rocket|launch vehicle|'
    r'orbital|propellant|avionics|flight control|cockpit|helicopter|rotorcraft|'
    r'supersonic|mach number|payload|gimbal|telemetry|airframe|landing gear|uav|quadcopter)\b',
    re.IGNORECASE,
)
ASTRO_RE = re.compile(
    r'\b(galaxy|galaxies|supernova|black hole|exoplanet|nebula|quasar|pulsar|'
    r'astrophysics|cosmology|redshift|parsec|light-year|constellation|telescope|'
    r'spectroscopy|accretion disk|white dwarf|neutron star|dark matter|dark energy|'
    r'milky way|interstellar|celestial|main sequence|hubble)\b',
    re.IGNORECASE,
)
MATH_RE = re.compile(
    r'\b(theorem|proof|equation|derivative|integral|polynomial|matrix|eigenvalue|'
    r'probability|variance|combinatorics|algorithm|lemma|corollary|inequality|'
    r'logarithm|factorial|modulo|differential|integral calculus|linear algebra|solve for)\b',
    re.IGNORECASE,
)


def _doc_split(text: str) -> str:
    h = hashlib.sha256(text.encode('utf-8', errors='ignore')).digest()
    bucket = int.from_bytes(h[:4], 'big') % 100
    if bucket < 96:
        return 'train'
    if bucket < 98:
        return 'val'
    return 'test'


def _classify_edu(text: str) -> str | None:
    med = len(MED_RE.findall(text))
    aero = len(AERO_RE.findall(text))
    astro = len(ASTRO_RE.findall(text))
    math_hits = len(MATH_RE.findall(text))
    if med >= 3 and med > aero and med > astro:
        return 'domain_medicine'
    if aero >= 3 and aero > med and aero > astro:
        return 'domain_aerospace'
    if astro >= 3 and astro > med and astro > aero:
        return 'domain_astrophysics'
    if math_hits >= 3 and med == 0 and aero == 0 and astro == 0:
        return 'stage3_reasoning'
    # Clean general prose free of heavy target-domain terminology for collateral eval.
    if med == 0 and aero == 0 and astro == 0:
        return 'general_edu'
    return None


def _stream_tinystories():
    from datasets import load_dataset
    repo = 'roneneldan/TinyStories'
    ds = load_dataset(repo, revision=REVISIONS[repo], split='train', streaming=True)
    for row in ds:
        txt = (row.get('text') or '').strip()
        if len(txt) >= 120:
            yield txt


def _stream_fineweb_edu():
    from datasets import load_dataset
    repo = 'HuggingFaceFW/fineweb-edu'
    ds = load_dataset(repo, 'sample-10BT', revision=REVISIONS[repo], split='train', streaming=True)
    for row in ds:
        txt = (row.get('text') or '').strip()
        if len(txt) >= 200:
            yield txt


def _stream_gsm8k(split: str = 'train'):
    from datasets import load_dataset
    repo = 'openai/gsm8k'
    ds = load_dataset(repo, 'main', revision=REVISIONS[repo], split=split, streaming=True)
    for row in ds:
        q = (row.get('question') or '').strip()
        a = (row.get('answer') or '').strip()
        if q and a:
            yield f'Question: {q}\nSolution: {a}'


def _train_bpe_tokenizer(sample_texts: list[str], out_path: Path, vocab_size: int = VOCAB_SIZE) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token='<|unk|>'))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(sample_texts, trainer=trainer)
    tok.save(str(out_path))
    return tok


def _sha(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class _ShardWriter:
    def __init__(self, path: Path, stack: ExitStack):
        self.path = path
        self.index = path.with_suffix('.docs.jsonl')
        self.fh = stack.enter_context(path.open('xb'))
        self.records = stack.enter_context(self.index.open('x', encoding='utf-8'))
        self.tokens = self.docs = 0

    def write(self, ids: list[int], eos_id: int, text: str, source: str) -> None:
        arr = np.asarray(ids + [eos_id], dtype='<u2')
        self.fh.write(arr.tobytes())
        row = dict(sha256=hashlib.sha256(text.encode()).hexdigest(), source=source,
                   offset=self.tokens, tokens=int(arr.size))
        self.records.write(json.dumps(row) + '\n')
        self.tokens += int(arr.size)
        self.docs += 1

    def close(self) -> dict:
        self.fh.close()
        self.records.close()
        if self.tokens == 0:
            raise ValueError(f'Empty shard {self.path.name}. Increase the document scan budget.')
        return dict(path=self.path.name, tokens=self.tokens, docs=self.docs, sha256=_sha(self.path),
                    index=self.index.name, index_sha256=_sha(self.index))


def build_real_corpus(tier: str = 'smoke', out_dir: Path | None = None,
                      tok_sample_docs: int = 12000, max_edu_scan: int | None = None,
                      tokenizer_path: Path | None = None) -> dict:
    """Build in a sibling directory, so interrupted downloads cannot mix two runs."""
    if tier not in TIER_TARGETS_TRAIN_TOKS:
        raise ValueError(f'Unknown tier: {tier}')
    root = OUT_ROOT / tier if out_dir is None else Path(out_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f'Choose an empty --out-dir to preserve the existing corpus: {root}')
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        staging = Path(tmp) / 'corpus'
        staging.mkdir()
        with ExitStack() as stack:
            manifest = _build(tier, staging, tok_sample_docs, max_edu_scan, tokenizer_path, stack)
        staging.rename(root)
    return manifest


def _build(tier, root, tok_sample_docs, max_edu_scan, tokenizer_path, stack):
    t0 = time.monotonic()
    targets = dict(TIER_TARGETS_TRAIN_TOKS[tier])
    eval_target = max(300_000, min(1_500_000, targets['domain_medicine'] // 20))

    print(f'[real_corpus] Building tier={tier} into {root} (eval_target={eval_target:,} tok/slice/split)', flush=True)

    def doc_key(text: str) -> bytes:
        return hashlib.sha256(' '.join(text.casefold().split()).encode()).digest()

    tokenizer_docs = set()
    # Pass 1: gather tokenizer sample strictly from TRAIN split documents only.
    tok_path = root / 'tokenizer_32k.json'
    if tokenizer_path is not None:
        shutil.copyfile(tokenizer_path, tok_path)
        tok = Tokenizer.from_file(str(tok_path))
    else:
        if tok_sample_docs < 4:
            raise ValueError('Use at least four BPE training documents')
        sample_docs: list[str] = []
        n_easy = tok_sample_docs // 4
        n_edu = tok_sample_docs - n_easy
        for txt in _stream_tinystories():
            if _doc_split(txt) == 'train':
                tokenizer_docs.add(doc_key(txt))
                sample_docs.append(txt[:4000])
                if len(sample_docs) >= n_easy:
                    break
        if len(sample_docs) != n_easy:
            raise ValueError('Insufficient eligible TinyStories training documents')
        for txt in _stream_fineweb_edu():
            if _doc_split(txt) == 'train':
                tokenizer_docs.add(doc_key(txt))
                sample_docs.append(txt[:4000])
                if len(sample_docs) >= n_easy + n_edu:
                    break
        if len(sample_docs) != tok_sample_docs:
            raise ValueError('Insufficient eligible BPE training documents')
        print(f'[real_corpus] Training ByteLevel BPE vocab={VOCAB_SIZE} on {len(sample_docs)} train-only docs...', flush=True)
        tok = _train_bpe_tokenizer(sample_docs, tok_path, vocab_size=VOCAB_SIZE)

    if tok.get_vocab_size() != VOCAB_SIZE or [tok.token_to_id(t) for t in SPECIAL_TOKENS] != [0, 1, 2, 3]:
        raise ValueError('Incompatible tokenizer vocabulary or special tokens')
    eos_id = int(tok.token_to_id('<|eos|>'))
    slices = list(targets.keys())
    writers = {
        (sp, sl): _ShardWriter(root / f'{sp}_{sl}.bin', stack)
        for sp in ('train', 'val', 'test')
        for sl in slices
    }

    def need_any(slice_names: list[str]) -> bool:
        for sl in slice_names:
            if writers[('train', sl)].tokens < targets[sl]:
                return True
            if writers[('val', sl)].tokens < eval_target or writers[('test', sl)].tokens < eval_target:
                return True
        return False

    # Reserve tokenizer examples for training. For other collisions keep the
    # first written split and count later exclusions. Never silently drop an
    # official GSM8K test example that collides with training or validation.
    partitions: dict[bytes, str] = {}
    repeat_counts = dict(train=0, val=0, test=0)
    excluded = dict(train=0, val=0, test=0)
    pending: dict[tuple[str, str], list[tuple[str, str]]] = {}
    batch_sz = 256

    def flush_bucket(sp: str, sl: str) -> None:
        buf = pending.pop((sp, sl), None)
        if not buf:
            return
        w = writers[(sp, sl)]
        cap = targets[sl] if sp == 'train' else eval_target
        if w.tokens >= cap:
            return
        encs = tok.encode_batch([text for text, _ in buf])
        for enc, (text, source) in zip(encs, buf, strict=True):
            if w.tokens >= cap:
                break
            ids = enc.ids
            if len(ids) >= 16:
                key = doc_key(text)
                if partitions.get(key, sp) != sp or (sp != 'train' and key in tokenizer_docs):
                    if source == 'gsm8k/test':
                        raise ValueError(f'GSM8K test collision for document {key.hex()}')
                    excluded[sp] += 1
                    continue
                if key in partitions:
                    repeat_counts[sp] += 1
                partitions[key] = sp
                w.write(ids, eos_id, text, source)

    def encode_and_write(sp: str, sl: str, txt: str, cap: int, source: str) -> None:
        w = writers[(sp, sl)]
        if w.tokens >= cap:
            return
        buf = pending.setdefault((sp, sl), [])
        buf.append((txt, source))
        if len(buf) >= batch_sz:
            flush_bucket(sp, sl)

    # Slice 1: stage1_easy (TinyStories)
    print('[real_corpus] Streaming TinyStories...', flush=True)
    for txt in _stream_tinystories():
        sp = _doc_split(txt)
        cap = targets['stage1_easy'] if sp == 'train' else eval_target
        encode_and_write(sp, 'stage1_easy', txt, cap, 'TinyStories')
        if not need_any(['stage1_easy']):
            break
    for sp in ('train', 'val', 'test'):
        flush_bucket(sp, 'stage1_easy')
    print(f'  stage1_easy train={writers[("train","stage1_easy")].tokens:,} val={writers[("val","stage1_easy")].tokens:,} test={writers[("test","stage1_easy")].tokens:,}', flush=True)

    # Slice 6a: GSM8K real step-by-step math reasoning (official train -> train/val, official test -> sealed test!)
    print('[real_corpus] Streaming GSM8K...', flush=True)
    for txt in _stream_gsm8k('train'):
        sp = 'val' if _doc_split(txt) == 'val' else 'train'
        encode_and_write(sp, 'stage3_reasoning', txt, targets['stage3_reasoning'] if sp == 'train' else eval_target, 'gsm8k/train')
    for txt in _stream_gsm8k('test'):
        encode_and_write('test', 'stage3_reasoning', txt, eval_target, 'gsm8k/test')
    for sp in ('train', 'val', 'test'):
        flush_bucket(sp, 'stage3_reasoning')
    print(f'  gsm8k added: train={writers[("train","stage3_reasoning")].tokens:,} val={writers[("val","stage3_reasoning")].tokens:,} test={writers[("test","stage3_reasoning")].tokens:,}', flush=True)

    # Slices 2-6b: FineWeb-Edu single streaming pass routed into clean general + 3 real domains + STEM reasoning.
    edu_slices = ['general_edu', 'domain_medicine', 'domain_aerospace', 'domain_astrophysics', 'stage3_reasoning']
    scan_cap = max_edu_scan if max_edu_scan is not None else (350_000 if tier == 'smoke' else (1_000_000 if tier == 'med250' else 4_000_000))
    print(f'[real_corpus] Streaming FineWeb-Edu (max_scan={scan_cap:,} docs)...', flush=True)
    seen = 0
    for txt in _stream_fineweb_edu():
        seen += 1
        sl = _classify_edu(txt)
        if sl is not None:
            sp = _doc_split(txt)
            # Keep GSM8K test strictly sealed in test_stage3_reasoning without mixing train-only fallback.
            cap = targets[sl] if sp == 'train' else eval_target
            if writers[(sp, sl)].tokens < cap:
                encode_and_write(sp, sl, txt, cap, 'fineweb-edu/sample-10BT')
        if seen % 25_000 == 0:
            stats = ' '.join(f'{sl}={writers[("train", sl)].tokens // 1_000_000}M' for sl in edu_slices)
            print(f'  scanned={seen:,} | {stats}', flush=True)
        if seen >= scan_cap or not need_any(edu_slices):
            break
    for key in list(pending.keys()):
        flush_bucket(key[0], key[1])

    manifest_shards = {}
    for (sp, sl), w in sorted(writers.items()):
        manifest_shards[f'{sp}_{sl}'] = w.close()

    total_train = sum(manifest_shards[f'train_{sl}']['tokens'] for sl in slices)
    total_val = sum(manifest_shards[f'val_{sl}']['tokens'] for sl in slices)
    total_test = sum(manifest_shards[f'test_{sl}']['tokens'] for sl in slices)
    manifest = dict(
        tier=tier,
        vocab_size=VOCAB_SIZE,
        eos_id=eos_id,
        tokenizer=tok_path.name,
        tokenizer_sha256=_sha(tok_path),
        tokenizer_origin='provided' if tokenizer_path else 'trained',
        tokenizer_sample_docs=None if tokenizer_path else tok_sample_docs,
        tokenizers_version=tokenizers.__version__,
        source_revisions=REVISIONS,
        fineweb_configuration='sample-10BT',
        max_edu_scan=scan_cap,
        split_rule='SHA-256 first four bytes, big-endian modulo 100: 0-95 train, 96-97 val, 98-99 test. '
                   'GSM8K official test stays test. Official train uses 96-97 as val and all others as train.',
        casefold_whitespace_repeats=repeat_counts,
        cross_split_excluded=excluded,
        duplicate_policy='Casefold and collapse whitespace. Reserve new tokenizer samples for train, '
                         'keep first written split, fail on conflicting GSM8K test records.',
        slices=slices,
        targets_train_tokens=targets,
        eval_target_tokens=eval_target,
        total_train_tokens=total_train,
        total_val_tokens=total_val,
        total_test_tokens=total_test,
        edu_docs_scanned=seen,
        elapsed_seconds=round(time.monotonic() - t0, 2),
        shards=manifest_shards,
    )
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f'[real_corpus DONE] tier={tier} train={total_train:,} val={total_val:,} test={total_test:,} t={manifest["elapsed_seconds"]}s', flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description='Build Track 11 real-English curriculum token shards.')
    parser.add_argument('--tier', choices=tuple(TIER_TARGETS_TRAIN_TOKS.keys()), default='smoke')
    parser.add_argument('--out-dir', type=str, default='')
    parser.add_argument('--tokenizer', type=Path, help='Explicit BPE file to reuse instead of training a new one')
    parser.add_argument('--tok-sample-docs', type=int, default=12000)
    parser.add_argument('--max-edu-scan', type=int, default=None)
    args = parser.parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else None
    build_real_corpus(args.tier, out_dir=out_dir, tok_sample_docs=args.tok_sample_docs, max_edu_scan=args.max_edu_scan,
                      tokenizer_path=args.tokenizer)


if __name__ == '__main__':
    main()
