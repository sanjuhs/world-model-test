"""Matched question answering on the validation portion of corpus_v2 only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import io
import json
from pathlib import Path
import re
from statistics import mean

import tokenizers
import torch

from curriculum.loader import BOS, EOS, PAD
from . import phase2_train as train

OUT = train.OUT / "qa"
SOURCES = ("comprehension", "social")
STAGES = range(1, 5)
BATCH = 24


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text())


def inputs():
    root = train.V2
    manifest = read(root / "manifest.json")
    tokenizer = root / "tokenizer.json"
    check(train.sha(tokenizer) == manifest["tokenizer"] == train.sha(train.p.DATA / tokenizer.name),
          "Tokenizer differs from v1")
    tok = tokenizers.Tokenizer.from_file(str(tokenizer))
    check(tok.get_vocab_size() == 4096 and tok.token_to_id("<eos>") == EOS, "Tokenizer IDs")
    records, hashes = [], {}
    for lesson in STAGES:
        stem = f"val_{lesson}"
        note = manifest["parts"][stem]
        for ext in (".jsonl", ".bin"):
            path = root / (stem + ext)
            hashes[path.name] = train.sha(path)
            check(hashes[path.name] == note["sha256"][ext], f"Changed {path}")
        raw = (root / (stem + ".bin")).read_bytes()
        counts = Counter()
        with (root / (stem + ".jsonl")).open(encoding="utf8") as stream:
            for row in map(json.loads, stream):
                check((row["split"], row["stage"]) == ("val", lesson), "Unexpected data partition")
                if row["source"] not in SOURCES:
                    continue
                ids = tok.encode(row["text"]).ids + [EOS]
                start = row["offset"] * 2
                expected = b"".join(t.to_bytes(2, "little") for t in ids)
                check(row["mode"] == "qa" and len(ids) == row["tokens"] <= 128
                      and expected == raw[start:start+len(expected)], f"Bad payload {row['id']}")
                counts[row["source"]] += len(ids)
                records.append(row)
        for name in SOURCES:
            check(counts[name] == note["source_tokens"][name] > 0, f"Missing {name} rows")
    files = [Path(__file__), Path(train.__file__), train.p.ROOT / "network.py",
             train.p.ROOT / "progression.py", train.p.ROOT / "tied_lm.py",
             train.p.ROOT.parent / "curriculum/loader.py"]
    meta = dict(split="val", tokenizer=manifest["tokenizer"], manifest=train.sha(root/"manifest.json"),
                validation=hashes, sources={path.name: train.sha(path) for path in files},
                torch=str(torch.__version__), tokenizers=tokenizers.__version__)
    return meta, prepare(records, tok)


def prepare(records, tok):
    """Sort alternatives once per family. Prompt tokens never contain its candidate list."""
    grouped = defaultdict(list)
    seen = set()
    for r in records:
        check(r["id"] not in seen and r["prompt"] + r["answer"] == r["text"], "Malformed QA")
        seen.add(r["id"])
        grouped[r["source"], r["family"]].append(r)
    families, jobs = [], []
    for (source, family), group in sorted(grouped.items()):
        # Row i has correct answer i. This is used for scoring only.
        group.sort(key=lambda r: r["answer"])
        answers = [r["answer"] for r in group]
        task = group[0]["task"]
        n = 4 if source == "social" and task == "statement" else 2
        check(len(group) == len(set(answers)) == n, f"Incomplete family {family}")
        levels = {(r["task"], r["lesson"], r.get("source_lesson", r["lesson"])) for r in group}
        check(len(levels) == 1, f"Mixed tasks for {family}")
        _, lesson, level = levels.pop()
        check(1 <= level <= lesson <= 4, "Invalid task level")
        prompts = [r["prompt"] for r in group]
        questions = {p.split("\nQ: ", 1)[-1] for p in prompts}
        bags = {tuple(sorted(re.findall(r"\w+", p.casefold()))) for p in prompts}
        check(len(bags) == len(questions) == 1 and len(set(prompts)) == n
              and all("\nQ: " in p and p.endswith("\nA:") for p in prompts),
              f"Not a matched context edit {family}")
        families.append(dict(source=source, family=family, task=task, lesson=lesson, level=level,
                             ids=[r["id"] for r in group], answers=answers))
        # One additional prefix per family gives a direct fixed-question control.
        for prompt in prompts + ["Q: " + questions.pop()]:
            prefix = [BOS] + tok.encode(prompt).ids
            for answer in answers:
                tail = tok.encode(answer).ids + [EOS]
                check(tok.encode(prompt + answer).ids == prefix[1:] + tail[:-1],
                      "Tokenization crosses answer boundary")
                jobs.append((prefix, tail))
    check(bool(families), "No QA families")
    return families, jobs


@torch.inference_mode()
def predictions(net, jobs):
    """Score only suffix tokens. Greedy exact fails at the first wrong argmax."""
    chunks = []
    for i, (prefix, suffix) in enumerate(jobs):
        # Native windows are 128 tokens. An alternative longer than the gold
        # answer may overflow. Keep the latest 128 inputs for each extra step.
        sequence = prefix + suffix[:-1]
        start = len(prefix)-1
        check(0 <= start < 128, "Prompt alone exceeds context")
        size = min(128, len(sequence))
        chunks.append((i, sequence[:size], start, suffix[:size-start]))
        for pos in range(size, len(sequence)):
            chunks.append((i, sequence[pos-127:pos+1], 127, [suffix[pos-start]]))
    chunks.sort(key=lambda t: len(t[1]))
    scores, exact = [0.] * len(jobs), [True] * len(jobs)
    net.eval()
    for first in range(0, len(chunks), BATCH):
        batch = chunks[first:first+BATCH]
        x = torch.full((len(batch), len(batch[-1][1])), PAD, dtype=torch.long)
        rows, cols, targets = [], [], []
        for b, (_, ids, start, tail) in enumerate(batch):
            x[b, :len(ids)] = torch.tensor(ids)
            rows.extend([b] * len(tail))
            cols.extend(range(start, start + len(tail)))
            targets.extend(tail)
        states = net.encode(x)[0][-1]
        scores_b = net.logits(states[rows, cols])
        gold = torch.tensor(targets)
        logp = scores_b.log_softmax(-1).gather(1, gold[:, None])[:, 0]
        correct = scores_b.argmax(-1) == gold
        check(torch.isfinite(logp).all(), "Nonfinite answer score")
        at = 0
        for i, _, _, tail in batch:
            end = at + len(tail)
            scores[i] += logp[at:end].double().sum().item()
            exact[i] = exact[i] and correct[at:end].all().item()
            at = end
    return list(zip(scores, exact))


def winner(scores):
    best = max(scores)
    return scores.index(best) if scores.count(best) == 1 else None


def family_scores(families, outputs):
    results, at = [], 0
    for family in families:
        n = len(family["ids"])
        values = outputs[at:at+n*(n+1)]
        at += len(values)
        scores = [[v[0] for v in values[i*n:(i+1)*n]] for i in range(n+1)]
        greedy = [values[i*n+i][1] for i in range(n)]
        question_exact = [v[1] for v in values[-n:]]
        winners = list(map(winner, scores))
        # Mean change in preference for i over j from swapping passage j
        # for passage i, halved to express it per decision. Additive answer
        # preferences common to both stories cancel in this contrast.
        swaps = [(i, j) for i in range(n) for j in range(i)]
        effects = [((scores[i][i]-scores[i][j]) - (scores[j][i]-scores[j][j])) / 2
                   for i, j in swaps]
        flips = [winners[i] is not None and winners[j] is not None and winners[i] != winners[j]
                 for i, j in swaps]
        results.append(dict(**family, logp=scores[:-1], question_logp=scores[-1],
            choice=winners[:-1], question_choice=winners[-1], exact=greedy,
            question_exact=question_exact, swaps=len(swaps), flips=sum(flips),
            effects=effects))
    check(at == len(outputs), "Extra or missing answer scores")
    return results


def summarize(results):
    bins = defaultdict(list)
    for r in results:
        tier = "easy" if r["level"] <= 2 else "hard"
        for key in ["all", tier, r["source"], r["source"]+"_"+tier,
                    "level_"+str(r["level"]), "task_"+r["task"]]:
            bins[key].append(r)
    metrics = {}
    for key, rows in sorted(bins.items()):
        n = sum(len(r["ids"]) for r in rows)
        hits = [sum(i == choice for i, choice in enumerate(r["choice"])) for r in rows]
        whole = sum(h == len(r["ids"]) for h, r in zip(hits, rows))
        exact = sum(sum(r["exact"]) for r in rows)
        all_exact = sum(all(r["exact"]) for r in rows)
        qhits = sum(r["question_choice"] is not None for r in rows)
        qexact = sum(sum(r["question_exact"]) for r in rows)
        check(qexact <= len(rows), "A fixed question generated two different exact answers")
        metrics[key] = dict(n=n, groups=len(rows), hits=sum(hits), choice=sum(hits)/n,
            whole_hits=whole, whole=whole/len(rows), exact_hits=exact, exact=exact/n,
            whole_exact_hits=all_exact, whole_exact=all_exact/len(rows),
            question_choice=qhits/n, question_exact=qexact/n, blind_ceiling=len(rows)/n,
            change=mean(r["flips"]/r["swaps"] for r in rows),
            contrast=mean(mean(r["effects"]) for r in rows))
    return metrics


def checkpoints():
    for kind in train.KINDS:
        for seed in train.SEEDS:
            parent = train.origin(kind, seed)
            if not parent.exists() or not parent.with_suffix(".json").exists():
                continue
            yield "origin", kind, seed, 4, parent
            for branch in ("fresh", "replay"):
                directory = train.OUT / branch / f"{kind}_{seed}"
                for stage in range(5, 9):
                    path = directory / f"{kind}_{seed}_s{stage}.pt"
                    if path.exists() and path.with_suffix(".json").exists():
                        yield branch, kind, seed, stage, path


def evaluate(spec, prepared, digest, verify):
    branch, kind, seed, stage, path = spec
    side = path.with_suffix(".json")
    meta = dict(kind=kind, seed=seed, stage=stage, depth=8, width=64)
    record = read(side)
    check(all(record[k] == v for k, v in meta.items()), f"Checkpoint metadata mismatch {side}")
    model = dict(**meta, branch=branch, sha256=train.sha(path), record=train.sha(side), inputs=digest)
    if stage > 4:
        sources = read(path.parent/"sources.json")
        parent = train.origin(kind, seed)
        check(sources[str(parent.relative_to(train.p.ROOT.parent))] == train.sha(parent),
              "Wrong stage-four parent")
        manifest = (train.V2 if branch == "fresh" else train.p.DATA)/"manifest.json"
        check(record["settings"]["tag"] == branch
              and record["settings"]["train_manifest"] == train.sha(manifest),
              "Different continuation corpus")
    dest = OUT / f"{branch}_{path.stem}.json"
    if dest.exists():
        saved = read(dest)
        if saved["model"] == model:
            check(summarize(saved["families"]) == saved["metrics"], f"Bad cache {dest}")
            return dict(**model, metrics=saved["metrics"], file=dest.name, result_sha256=train.sha(dest))
    check(not verify, f"Missing or stale result {dest}")
    blob = path.read_bytes()
    check(hashlib.sha256(blob).hexdigest() == model["sha256"], "Checkpoint changed while reading")
    saved = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")
    check(all(saved[k] == v for k, v in meta.items()), "Invalid model identity")
    net = train.load(io.BytesIO(blob))
    check(not net.training and all(torch.isfinite(p).all() for p in net.parameters()),
          "Invalid frozen model")
    if kind != "signed":
        check(all(p.min() >= 0 for p in net.parameters()), "Unexpected negative parameter")
    groups, jobs = prepared
    results = family_scores(groups, predictions(net, jobs))
    metrics = summarize(results)
    train.p.write_json(dest, dict(model=model, families=results, metrics=metrics))
    print(dest.stem, metrics["all"]["whole_hits"], "/", len(results), "whole groups", flush=True)
    return dict(**model, metrics=metrics, file=dest.name, result_sha256=train.sha(dest))


def report(summary):
    rows = summary["models"]
    first = rows[0]["metrics"]
    lines = ["# Do answers follow the changed story?", "",
        "Validation only. Each family has one fixed question and the same case-folded word counts "
        "across stories. The right answer changes. Social statements have four alternatives, "
        "other families have two. Every candidate comes from that family. The model receives "
        "no answer list or task label. A fixed question or word-count rule can solve at most "
        "one example per family and zero whole families.", "",
        "| Subset | Prompts | Families | Blind choice ceiling |",
        "|---|---:|---:|---:|"]
    parts = ["all", "easy", "hard"] + [s+"_"+t for s in SOURCES for t in ("easy", "hard")]
    for key in parts:
        m = first[key]
        lines.append(f"| {key} | {m['n']} | {m['groups']} | {m['blind_ceiling']:.2%} |")
    lines += ["", "Easy means original skill levels 1–2. Hard means levels 3–4. "
        "A revision retains the original skill level even when packed in a later lesson. "
        "Compare the two sources separately because their challenge types and group sizes differ.",
        "", "## Mean results across available seeds", "",
        "Choice compares the total log probabilities of complete answers, with punctuation and EOS. "
        "A tie fails. Whole requires every changed story in a family correct. Exact checks every "
        "greedy decision over all 4,096 tokens along the gold prefix, including the end marker. "
        "One wrong token makes an exact answer impossible. Question-only keeps the same answer "
        "options for scoring but removes the story. The model never sees those options together.", "",
        "| Branch | Model | Stage | Seeds | Choice | Whole | Exact | Whole exact | Question-only choice | Question-only exact |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    groups = defaultdict(list)
    for row in rows:
        groups[row["kind"], row["stage"], row["branch"]].append(row)
    def average(cohort, key, metric):
        return mean(r["metrics"][key][metric] for r in cohort)
    for (kind, stage, branch), cohort in sorted(groups.items()):
        vals = [average(cohort, "all", m) for m in
                ("choice", "whole", "exact", "whole_exact", "question_choice", "question_exact")]
        lines.append(f"| {branch} | {kind} | {stage} | {len(cohort)} | " +
                     " | ".join(f"{v:.2%}" for v in vals)+" |")
    lines += ["", "## Whole families by skill and sensitivity to the edit", "",
        "Switch is the fraction of context pairs where the winning answer changes, including wrong "
        "switches. Contrast measures how much the edit favors the appropriate answer. For each "
        "pair i and j, take the log odds of answer i against j on story i, subtract the same "
        "log odds on story j, and halve. Average over pairs within a family and then families. "
        "Positive values favor the intended direction even if the top answer stays fixed. "
        "The intervention changes input words or their order. It does not steer or identify neurons.", "",
        "| Branch | Model | Stage | Comprehension easy | Comprehension hard | Social easy | Social hard | Switch | Contrast (nats) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (kind, stage, branch), cohort in sorted(groups.items()):
        vals = [average(cohort, k, "whole") for k in parts[3:]]
        lines.append(f"| {branch} | {kind} | {stage} | " +
            " | ".join(f"{v:.2%}" for v in vals) +
            f" | {average(cohort,'all','change'):.2%} | {average(cohort,'all','contrast'):+.4f} |")
    lines += ["", "## Per checkpoint", "",
        "| Record | Choice | Whole | Exact | Easy whole | Hard whole |",
        "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        m = r["metrics"]
        display = [f"{m['all'][k]}/{m['all'][n]}" for k,n in
                   (("hits","n"),("whole_hits","groups"),("exact_hits","n"))]
        lines.append(f"| [{r['file'][:-5]}]({r['file']}) | " + " | ".join(display)
                     + f" | {m['easy']['whole']:.2%} | {m['hard']['whole']:.2%} |")
    lines += ["", "Origin is the shuffled v1 checkpoint. Every later stage adds roughly ten million "
        "tokens. Only compare fresh and replay at the same stage and on the same seeds. A mean "
        "over fewer than three seeds is provisional. These validation questions are reused at "
        "each checkpoint. A successful input swap can reflect template shortcuts. Exact match "
        "rejects paraphrases. The scores do not establish general reasoning or module isolation.", "",
        "[Full metrics by task and level](summary.json) · [Scorer](../../../phase2_qa.py)", ""]
    return "\n".join(lines)


def run(verify, data_only):
    meta, prepared = inputs()
    meta["families"] = len(prepared[0])
    meta["overflow_jobs"] = sum(len(x)+len(y)-1 > 128 for x,y in prepared[1])
    print(meta["families"], "validation families,", meta["overflow_jobs"], "overflow jobs")
    if data_only:
        return
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    rows = [evaluate(spec, prepared, digest, verify) for spec in checkpoints()]
    check(rows, "No completed language models available")
    summary = dict(inputs=meta, models=rows)
    markdown = report(summary)
    if not verify:
        train.p.write_json(OUT/"summary.json", summary)
        (OUT/"README.md").write_text(markdown, encoding="utf8")
    check(read(OUT/"summary.json") == summary and (OUT/"README.md").read_text() == markdown,
          "Report differs, rerun to refresh")
    print("Verified", len(rows), "checkpoints")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_mutually_exclusive_group()
    actions.add_argument("--verify", action="store_true")
    actions.add_argument("--check-data", action="store_true")
    options = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(options.verify, options.check_data)
