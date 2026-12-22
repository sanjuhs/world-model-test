"""Read-only corpus checks. Emit an audit, coverage table and diagnostic set.

Run with python -m curriculum.verify after building the corpus. All reports are
derived from the existing files. A failed check stops publication of new reports.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from . import build, exam, objects, stories

FACETS = ("kind", "part", "use", "place", "find_use", "link", "owner_use",
          "cause", "effect", "transfer", "perspective_use")
LABELS = {"true": "truth", "mistaken": "mistake", "deception": "lie", "unknown": "unknown"}
PAIR_TASKS = ("identify_item", "find_container", "preference_evidence", "belief_location")
SPLITS = ("train", "val", "test")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_files(manifest):
    parts = {f"{s}_{i}" for s in SPLITS for i in range(1, 5)}
    expected = {"tokenizer.json"} | {p + ext for p in parts for ext in (".jsonl", ".bin")}
    check(set(manifest["parts"]) == parts, "unexpected splits or stages")
    check(set(manifest["sha256"]) == expected, "incomplete manifest")
    check(manifest["source_sha256"] == stories.HASHES, "unexpected source revision")
    for name, sha in manifest["sha256"].items():
        check(digest(build.DATA / name) == sha, f"bad hash for {name}")
    for name, sha in stories.HASHES.items():
        check(digest(stories.SOURCE / f"{name}.txt") == sha, f"bad source hash for {name}")
    tok = Tokenizer.from_file(str(build.DATA / "tokenizer.json"))
    check(tok.get_vocab_size() == manifest["vocabulary"] == 4096, "unexpected vocabulary")
    check(tok.token_to_id("<eos>") == manifest["end_of_text"] == 3, "unexpected EOS")
    check(manifest["format"] == "little-endian uint16", "unexpected format")
    return tok


def verify_group(group_id, rows):
    """Reconstruct the original group order to verify the identifier and labels."""
    check(len({(r["lesson"], r["source"], r["task"], r["question"]) for r in rows}) == 1,
          f"mismatched prompts in group {group_id}")
    r = rows[0]
    if r["source"] == "paired":
        check(len(rows) == 2 and r["task"] == PAIR_TASKS[r["lesson"]-1], group_id)
        f = r["facts"]
        common = {k: v for k, v in f.items() if k != "roles"}
        expected = (f["items"], f["colors"], ["yes", "no"], f["colors"])[r["lesson"]-1]
        rows.sort(key=lambda x: x["facts"]["roles"] != f["people"])
        for i, member in enumerate(rows):
            facts = dict(common, roles=f["people"][::1 - 2*i])
            check(member["facts"] == facts and member["answer"] == expected[i], group_id)
        kind = "pairs"
    else:
        check(len(rows) == 4 and r["source"] == "social" and r["task"] == "statement_kind", group_id)
        by_condition = {x["facts"]["condition"]: x for x in rows}
        check(by_condition.keys() == LABELS.keys(), group_id)
        rows = [by_condition[c] for c in LABELS]
        for field in ("speaker", "listener", "quote", "claim", "intended_belief", "item"):
            check(len({x["facts"][field] for x in rows}) == 1, group_id)
        claim, other = rows[0]["facts"]["claim"], rows[1]["facts"]["actual"]
        check(claim != other, group_id)
        for member, actual, belief in zip(rows, (claim, other, other, other), (claim, claim, other, None)):
            f = member["facts"]
            check(f["actual"] == actual and f["belief"] == belief and f["intended_belief"] == claim
                  and member["context"].endswith(f["quote"]) and member["answer"] == LABELS[f["condition"]],
                  group_id)
        kind = "quartets"
    expected_id = hashlib.sha256("".join(x["id"] for x in rows).encode()).hexdigest()[:16]
    check(group_id == expected_id, f"invalid group fingerprint {group_id}")
    return kind


def verify_object(row, inventory, coverage):
    f = row["facts"]
    noun, facet = f["noun"], f["facet"]
    obj = inventory[noun]
    check(row["task"] == "object_" + facet and facet in FACETS, row["id"])
    # Validate against the knowledge table, with independent role resolution.
    expected = {
        "kind": obj["kind"], "part": obj["part"], "place": obj["place"],
        "use": obj["use"].replace("my ", "their "), "find_use": noun,
        "link": f["person"], "owner_use": f["person"], "transfer": f["friend"],
        "perspective_use": f["person"], "cause": obj["change"], "effect": obj["result"],
    }
    check(row["answer"] == expected[facet], f"object answer {row['id']}")
    coverage[row["split"], noun, facet] += 1


def verify_part(name, part, tok, seen, group_ids, tiny_ids, inventory, coverage, samples):
    split, level = name.split("_")
    stage = int(level)
    path = build.DATA / name
    raw = np.memmap(path.with_suffix(".bin"), dtype="<u2", mode="r")
    check(len(raw) == part["tokens"], f"wrong binary size {name}")
    counts = {k: Counter() for k in ("mode_counts", "lesson_tokens", "task_counts", "source_tokens")}
    groups = defaultdict(list)
    max_length = Counter()
    offset = 0
    with path.with_suffix(".jsonl").open(encoding="utf-8") as stream:
        while batch := list(islice(stream, 1024)):
            rows = [json.loads(line) for line in batch]
            encoded = tok.encode_batch([r["text"] for r in rows])
            for r, enc in zip(rows, encoded):
                key = stories.fingerprint(r["context"] + " " + r["question"])
                check(key == r["id"] and key not in seen, f"invalid or repeated prompt {key}")
                seen.add(key)
                source, task, lesson = r["source"], r["task"], r["lesson"]
                check(r["split"] == split and r["stage"] == stage and 1 <= lesson <= stage, key)
                check(split == "train" or stage == lesson, f"unexpected evaluation replay {key}")
                prompt, suffix = build.render(r)
                mode = ("lm" if not suffix else "writing" if task in build.CREATIVE else "qa")
                check(mode == r["mode"] and prompt+suffix == r["text"] and bool(suffix) == bool(r["answer"]), key)
                check(not stories.RESERVED.search(r["text"]), f"reserved exam language {key}")
                ids = enc.ids
                n = len(ids) + 1
                check(n == r["tokens"] <= (256 if mode == "lm" else 128), f"length {key}")
                check(r["offset"] == offset and raw[offset:offset+n].tolist() == ids+[3], f"token mismatch {key}")
                check(min(ids) >= 4 and tok.decode(ids) == r["text"], f"special token or bad decode {key}")
                offset += n
                counts["source_tokens"][source] += n
                counts["mode_counts"][mode] += 1
                counts["lesson_tokens"][str(lesson)] += n
                counts["task_counts"][task] += 1
                max_length[mode] = max(max_length[mode], n)
                if source == "tiny":
                    origin = ("train" if split == "train" else "valid", r["facts"]["source_row"])
                    check(origin not in tiny_ids and mode == "lm", f"repeated source story {key}")
                    tiny_ids.add(origin)
                elif source == "objects":
                    verify_object(r, inventory, coverage)
                if source == "paired" or "group" in r:
                    groups[r["group"]].append(r)
                if split == "train" and lesson == stage:
                    samples.setdefault((stage, task), r)
    check(offset == part["tokens"] and sum(counts["mode_counts"].values()) == part["examples"], name)
    for field, data in counts.items():
        check(dict(data) == part[field], f"{name} {field} disagrees with manifest")
    kinds = Counter()
    for group_id, rows in groups.items():
        check(group_id not in group_ids, f"group across parts {group_id}")
        group_ids.add(group_id)
        kinds[verify_group(group_id, rows)] += 1
    return dict(max_tokens=max_length, groups=kinds, rows=part["examples"], tokens=offset)


def diagnostics(tok, seen):
    rows, keys = [], set()
    for row in exam.challenges():
        key = stories.fingerprint(row["context"]+" "+row["question"])
        check(key not in seen and key not in keys, f"diagnostic collision {key}")
        keys.add(key)
        prompt = build.render(row)[0]
        ids = tok.encode(prompt).ids
        check(len(ids) < 128 and min(ids) >= 4 and tok.decode(ids) == prompt, key)
        if row["mode"] == "qa":
            check(len(tok.encode("".join(build.render(row))).ids)+1 <= 128, key)
        rows.append(dict(row, id=key, split="diagnostic", prompt=prompt, prompt_tokens=len(ids)))
    return rows


def coverage_report(inventory, coverage):
    table = ["noun\tfacet\ttrain\tval\ttest"]
    for noun in sorted(inventory):
        for facet in FACETS:
            ns = [coverage[s, noun, facet] for s in SPLITS]
            check(ns[0] > 0, f"missing training coverage {noun}/{facet}")
            table.append("\t".join([noun, facet, *map(str, ns)]))
    stats = {}
    for split in SPLITS:
        cells = [coverage[split, noun, f] for noun in inventory for f in FACETS]
        stats[split] = dict(nouns=sum(any(coverage[split, n, f] for f in FACETS) for n in inventory),
                            occupied_cells=sum(n > 0 for n in cells),
                            examples=sum(cells), min_per_cell=min(cells), max_per_cell=max(cells),
                            facet_counts={f: sum(coverage[split, n, f] for n in inventory) for f in FACETS})
    return "\n".join(table)+"\n", stats


def preview(report, samples):
    train = report["totals"]["train"]
    lines = ["# A walk through the training corpus", "",
             f"Across four stages, **{train['examples']:,} examples** provide **{train['tokens']:,} tokens**. "
             "The questions and answers below come directly from the training files. "
             "Writing examples show one possible continuation.", "",
             "| Stage | Rows | Tokens |", "|---|---:|---:|"]
    for i in range(1, 5):
        p = report["parts"][f"train_{i}"]
        lines.append(f"| {i} | {p['rows']:,} | {p['tokens']:,} |")
    sets = [
        ("Identify people and things", ("identify_item", "object_part", "num_word")),
        ("Follow references and changes", ("pronoun_referent", "location_change", "addition")),
        ("Compare viewpoints and causes", ("viewpoint_rewrite", "belief", "object_cause")),
        ("Reason across events and write", ("statement_kind", "num_two_step", "creative_story")),
    ]
    for i, (label, tasks) in enumerate(sets, 1):
        lines.extend(["", f"## {i}. {label}"])
        for task in tasks:
            r = samples[i, task]
            lines.extend(["", r["context"], "", f"> {r['question']}", "", f"**{r['answer']}**"])
    lines.extend(["", "## Checks and limits", "",
                  f"All {report['unique_prompts']:,} corpus prompts are unique after case and punctuation normalization. "
                  f"The {report['diagnostics']['rows']} [diagnostics](diagnostics.jsonl) are separate from the corpus. "
                  "Questions may reuse vocabulary, facts and story patterns.", "",
                  "The [coverage table](coverage.tsv) counts examples for each object and question type. "
                  "The [audit](audit.json) checks file integrity, lengths, tokenization and selected answer rules. "
                  "These checks do not establish the accuracy or naturalness of every story.", ""])
    return "\n".join(lines)


def main():
    manifest_path = build.DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    tok = verify_files(manifest)
    inventory = {item["noun"]: item for item in objects.inventory()}
    coverage, samples = Counter(), {}
    seen, groups, tiny = set(), set(), set()
    parts = {}
    for name, part in sorted(manifest["parts"].items()):
        parts[name] = verify_part(name, part, tok, seen, groups, tiny, inventory, coverage, samples)
        print(f"{name} passed", flush=True)
    for split in SPLITS:
        matching = [part for name, part in parts.items() if name.startswith(split+"_")]
        check(manifest["totals"][split] == dict(examples=sum(p["rows"] for p in matching),
                                                tokens=sum(p["tokens"] for p in matching)), split)
    diag = diagnostics(tok, seen)
    tsv, facets = coverage_report(inventory, coverage)
    report = dict(status="passed", manifest_sha256=digest(manifest_path),
                  files_verified=len(manifest["sha256"]), source_files_verified=len(stories.HASHES),
                  unique_prompts=len(seen), unique_source_stories=len(tiny),
                  totals=manifest["totals"], parts=parts,
                  groups=sum((part["groups"] for part in parts.values()), Counter()),
                  objects=facets, diagnostics=dict(rows=len(diag), collisions=0,
                  modes=Counter(r["mode"] for r in diag), max_prompt_tokens=max(r["prompt_tokens"] for r in diag)))
    outputs = {"coverage.tsv": tsv, "PREVIEW.md": preview(report, samples),
               "diagnostics.jsonl": "".join(build.serialize(r)+"\n" for r in diag)}
    report["reports_sha256"] = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in outputs.items()}
    outputs["audit.json"] = json.dumps(report, indent=2, sort_keys=True)+"\n"
    for filename, text in outputs.items():
        (build.OUT / filename).write_text(text, encoding="utf-8")
    print(f"{len(seen):,} unique rows, {len(diag)} diagnostic examples, {len(groups):,} matched groups")


if __name__ == "__main__":
    main()
