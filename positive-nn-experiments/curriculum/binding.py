"""Paired, fixed-length two-person retrieval benchmark.

Run with python -m curriculum.binding to export the same records returned by
make_data(). No source corpus, external tokenizer or network access is needed.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

NAMES = "Ada Jo Mia Leo Zara Finn Pia Kai Ivy Max Ravi Ben Lina Anya Hugo Eli Omar Nina Tom Rose".split()
NOUNS = ("apple pear orange carrot plum peach cherry lemon fig mango banana grape "
         "ball cup bell pen key ribbon hat ring shell toy book coin spoon").split()
VOCAB = NAMES + NOUNS + ["kept", "the", ".", "Item", "by"]
INDEX = {word: i for i, word in enumerate(VOCAB)}
SEED = 1407
OUT = Path(__file__).resolve().parents[1] / "corpus_v1" / "binding"


def encode(prompt: str) -> list[int]:
    return [INDEX[word] for word in prompt.split()]


def decode(ids: list[int]) -> str:
    return " ".join(VOCAB[i] for i in ids)


def _pairs():
    # On an odd-sized ring each unordered pair has a unique shortest direction.
    # Each distance generates 25 pairs, and every noun appears on each side.
    ring = NOUNS.copy()
    random.Random(SEED).shuffle(ring)
    for distance in range(1, 13):
        split = {11: "val", 12: "test"}.get(distance, "train")
        for i, x in enumerate(ring):
            yield split, x, ring[(i + distance) % len(ring)]


def _group(person, friend, x, y):
    """Switch owners without moving the two noun tokens or changing the query."""
    records = []
    for a, b, answer, other in [(person, friend, x, y), (friend, person, y, x)]:
        prompt = f"{a} kept the {x} . {b} kept the {y} . Item kept by {person}"
        records.append(dict(ids=encode(prompt), answer=INDEX[answer], other=INDEX[other]))
    return records


def make_data() -> dict:
    """Return fresh prompt-only IDs with adjacent contrasts and a shared word vocabulary."""
    rng = random.Random(SEED)
    groups = {"train": [], "val": [], "test": []}
    for split, x, y in _pairs():
        for first, second in [(x, y), (y, x)]:
            # Everyone is the target once and distractor once per noun ordering.
            order = rng.sample(NAMES, len(NAMES))
            for i, person in enumerate(order):
                friend = order[(i + 1) % len(order)]
                pair = _group(person, friend, first, second)
                # Counterbalance the position of the answer even on even rows.
                if i % 2:
                    pair.reverse()
                groups[split].append(pair)
    data = {"vocab": VOCAB.copy()}
    for split, pairs in groups.items():
        rng.shuffle(pairs)
        data[split] = [dict(row, group=f"{split}_{i:05d}")
                       for i, pair in enumerate(pairs) for row in pair]
    return data


def main():
    data = make_data()
    vocab = data.pop("vocab")
    OUT.mkdir(exist_ok=True, parents=True)
    files = {"vocab.json": json.dumps(vocab) + "\n"}
    counts = {}
    for split, rows in data.items():
        lines = [json.dumps(row, separators=(",", ":")) for row in rows]
        files[split + ".jsonl"] = "\n".join(lines) + "\n"
        counts[split] = dict(rows=len(rows), groups=len(rows)//2,
            unordered_noun_pairs=len({tuple(sorted((r["answer"], r["other"]))) for r in rows}))
    manifest = dict(seed=SEED, vocab_size=len(vocab), splits=counts,
                    prompt_tokens=len(data["train"][0]["ids"]),
                    example_prompt=decode(data["train"][0]["ids"]),
                    answer=vocab[data["train"][0]["answer"]],
                    layout="Names at 0 and 5, noun candidates at 3 and 8, query name at 13. Zero based.",
                    grouping="Keep adjacent pairs together. Each member swaps the two owners.",
                    sha256={name: hashlib.sha256(text.encode()).hexdigest()
                            for name, text in files.items()})
    files["manifest.json"] = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    for name, text in files.items():
        (OUT / name).write_text(text, encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
