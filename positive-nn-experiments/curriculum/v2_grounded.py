"""Build or independently audit the two controlled v2 sources with the v1 tokenizer.

Run .venv/bin/python -B -m curriculum.v2_grounded [grounded|math] [--verify].
Each stage revisits earlier tasks with new examples. Name-only variants are excluded.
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

os.environ["TOKENIZERS_PARALLELISM"] = "false"
from tokenizers import Tokenizer
from .pairs import NAMES
from .stories import RESERVED, EXCLUDE

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/"corpus_v2"/"sources"
VOCAB = ROOT/"corpus_v1"/"data"/"tokenizer.json"
TARGET = {"grounded":1_020_000, "math":765_000}
SEED = 8123491
WORDS = re.compile("[a-z]+|[0-9]+")
NAME = re.compile(r"\b(?:"+"|".join(NAMES["train"]+NAMES["val"])+r")\b")
ARTICLE = re.compile(r"\b(?:a [aeiou]|an [b-df-hj-np-tv-z])", re.I)
END = re.compile(r'[.!?]"?$')


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def signature(text):
    # Mask proper names and punctuation before deduplication across every stage.
    clean = " ".join(WORDS.findall(NAME.sub("person",text).lower()))
    return hashlib.sha256(clean.encode()).hexdigest()[:24]


def module(source):
    if source == "grounded":
        from . import v2_grounded_world as gen
    else:
        from . import v2_grounded_math as gen
    return gen


def length(tok,text):
    enc = tok.encode(text,add_special_tokens=False)
    check(text == tok.decode(enc.ids) and min(enc.ids) >= 4, "Tokenizer round trip failure")
    return len(enc.ids)+1


def validate(text):
    check(text[0].isupper() or text[0].isdigit() or text.startswith('"'),text)
    check(text.isascii() and text == " ".join(text.split()) and text.count('"')%2==0 and END.search(text),text)
    check(not RESERVED.search(text) and not EXCLUDE.search(text),text)
    check(not ARTICLE.search(text),text)


def target(source,split):
    return TARGET[source] if split=="train" else 8500


def build(source,tok):
    gen = module(source)
    seen = set()
    for split,banks in (("train",gen.TRAIN),("val",gen.VAL)):
        out = DEST/f"{source}.{split}.jsonl"
        with out.with_suffix(".part").open("w",encoding="utf-8") as fp:
            for stage in range(1,5):
                rng = random.Random(f"{SEED}/{source}/{split}/{stage}")
                budget = target(source,split)
                fresh = banks[stage-1].split()
                prior = " ".join(banks[:stage-1]).split() if split=="train" else []
                counts = Counter()
                total = tries = 0
                while total < budget:
                    tries += 1
                    check(tries < budget, f"Insufficient variety {source} {stage}")
                    # Equal opportunity for each task. Previously exhausted
                    # combinations are simply rejected, never renamed or padded.
                    group = prior if prior and rng.random() < .25 else fresh
                    task = rng.choice(group)
                    text = gen.generate(rng,task,split)
                    token = signature(text)
                    if token in seen:
                        continue
                    validate(text)
                    n = length(tok,text)
                    if n > 128:
                        continue
                    seen.add(token)
                    counts[task] += 1
                    row = dict(text=text,id=f"{source}-{token}",source=source,stage=stage,
                               family=f"{source}_{task}")
                    fp.write(json.dumps(row,separators=(",",":"),ensure_ascii=False)+"\n")
                    total += n
                print(source,split,stage,total,"tokens",sum(counts.values()),"examples",len(counts),"families",flush=True)
        out.with_suffix(".part").replace(out)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(source,tok):
    gen = module(source)
    paths = [Path(__file__),Path(gen.__file__),VOCAB,*[ROOT/"curriculum"/name for name in
             ("objects.py","objects_home.tsv","objects_world.tsv","pairs.py","stories.py")]]
    report = dict(seed=SEED,inputs={str(p.relative_to(ROOT)):digest(p) for p in paths},splits={})
    used = set()
    families = set()
    for split,banks in (("train",gen.TRAIN),("val",gen.VAL)):
        file = DEST/f"{source}.{split}.jsonl"
        counts = Counter()
        opening = Counter()
        lengths = Counter()
        levels = {t:i for i,bank in enumerate(banks,1) for t in bank.split()}
        stages = [dict(tokens=0,examples=0,revisited_tokens=0) for _ in banks]
        for line in file.open(encoding="utf-8"):
            row = json.loads(line)
            text = row["text"]
            validate(text)
            token = signature(text)
            check(token not in used and row["id"] == f"{source}-{token}","Duplicate or invalid ID")
            used.add(token)
            n = length(tok,text)
            check(1 < n <= 128 and row["source"] == source, row)
            lengths[n] += 1
            task = row["family"].removeprefix(source+"_")
            counts[task] += 1
            stage = row["stage"]
            check(levels[task] <= stage <= 4, row)
            part = stages[stage-1]
            part["tokens"] += n
            part["examples"] += 1
            part["revisited_tokens"] += n if levels[task] < stage else 0
            prefix = NAME.sub("person",text).lower()
            opening[" ".join(WORDS.findall(prefix)[:8])] += 1
        check(set(counts)==set(levels) and not (families & set(counts)),"Incomplete or overlapping families")
        families.update(counts)
        check(all(target(source,split)<=s["tokens"]<target(source,split)+128 for s in stages),"Token budget")
        report["splits"][split] = dict(sha256=digest(file),tokens=sum(s["tokens"] for s in stages),
            examples=sum(counts.values()),stages=stages,families=dict(sorted(counts.items())),
            min_tokens=min(lengths),max_tokens=max(lengths),distinct_name_masked_first_eight=len(opening),
            most_common_name_masked_opening=opening.most_common(5))
    report["unique_name_masked_texts"] = len(used)
    print(source,"verified",len(used),"unique texts",flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",choices=tuple(TARGET),nargs="?")
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    tok=Tokenizer.from_file(str(VOCAB))
    check(tok.token_to_id("<eos>")==3 and tok.get_vocab_size()==4096,"Wrong tokenizer")
    DEST.mkdir(exist_ok=True,parents=True)
    for source in ([args.source] if args.source else TARGET):
        path=DEST/f"{source}.audit.json"
        if not args.verify:
            build(source,tok)
        audit_report=audit(source,tok)
        if args.verify:
            check(json.loads(path.read_text()) == json.loads(json.dumps(audit_report)), "Audit disagrees")
        else:
            path.write_text(json.dumps(audit_report,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
