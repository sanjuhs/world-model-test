"""Four-way owner tracking with unseen combinations of clause layouts.

Use make_data() or run python -m curriculum.flex. Vocabulary, noun splits and
14-token context match curriculum.binding. The final token is the query name.
A is an active clause and P is a compact inventory entry (e.g. "pear kept by
Ada ."). Both forms have five tokens, so no padding or role tags are needed.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter

from . import binding

OUT = binding.OUT.parent / "flex"
SEED = 4127
LAYOUTS = {"A": "{person} kept the {noun} .", "P": "{noun} kept by {person} ."}
QUERY = "Item kept by {person}"


def _group(people, items, layout):
    """Ask both queries, reverse the two clauses and ask in the same query order."""
    clauses = [LAYOUTS[form].format(person=p, noun=x)
               for p, x, form in zip(people, items, layout)]
    rows = []
    for step in (1, -1):
        context = " ".join(clauses[::step])
        for i, name in enumerate(people):
            ids = binding.encode(context + " " + QUERY.format(person=name))
            rows.append(dict(ids=ids, answer=binding.INDEX[items[i]],
                             other=binding.INDEX[items[1-i]], layout=layout[::step]))
    return rows


def _scenes(rng, split):
    """Ten non-overlapping pairs, plus two cross-pairs for training."""
    names = rng.sample(binding.NAMES, len(binding.NAMES))
    pairs = list(zip(names[:10], names[10:]))
    if split == "train":
        pairs.extend([(names[0], names[1]), (names[2], names[3])])
    rng.shuffle(pairs)
    for i, people in enumerate(pairs):
        yield people, "AA" if i % 2 == 0 else "PP"


def make_data() -> dict:
    """Build adjacent four-row groups. Keep groups intact for evaluation.

    Test and stress have identical group order and answer order. For every
    four-row group another group swaps the ownership assignment. Neither
    the group identifiers nor the layout labels are part of the prompt.
    """
    rng = random.Random(SEED)
    scenes = {"train": [], "val": [], "test": []}
    for split, x, y in binding._pairs():
        for people, layout in _scenes(rng, split):
            for items in ((x, y), (y, x)):
                scenes[split].append((people, items, layout))

    data = {"vocab": binding.VOCAB.copy()}
    for split, examples in scenes.items():
        rng.shuffle(examples)
        data[split] = [dict(row, group=f"{split}_{i:05d}")
                       for i, scene in enumerate(examples) for row in _group(*scene)]
    # Keep the first clause active in half the unreversed test scenes.
    mixed = ["AP", "PA"] * (len(scenes["test"]) // 2)
    rng.shuffle(mixed)
    data["stress"] = [dict(row, group=f"stress_{i:05d}")
                      for i, (people, items, _) in enumerate(scenes["test"])
                      for row in _group(people, items, mixed[i])]
    return data


def main():
    data = make_data()
    OUT.mkdir(exist_ok=True, parents=True)
    files = {"vocab.json": json.dumps(data.pop("vocab")) + "\n"}
    counts = {}
    for split, rows in data.items():
        files[split + ".jsonl"] = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
        counts[split] = dict(rows=len(rows), groups=len(rows)//4,
            layouts=Counter(row["layout"] for row in rows),
            unordered_noun_pairs=len({tuple(sorted((r["answer"], r["other"]))) for r in rows}))
    manifest = dict(seed=SEED, vocab_size=len(binding.VOCAB), prompt_tokens=14, splits=counts,
                    clauses=LAYOUTS, query=QUERY,
                    grouping="Both queries, then both queries after reversing the clauses. Score all four together.",
                    stress="Matched to test by row index. Only the combination of layouts changes.",
                    sha256={name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()})
    files["manifest.json"] = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    for name, text in files.items():
        (OUT / name).write_text(text, encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
