"""Offline final evaluation. Run .venv/bin/python -B -m positive_lab.final_exam.

All twelve primary runs must finish before this command opens any test files.
Optional --group paths add full runs to the report after that same gate.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from curriculum import loader
from .progression import ProgressiveLM, ROOT, RUNS, VOCAB, dataset, write_json

STAGES = (1, 2, 3, 4)
KINDS = ("signed", "A", "B", "C")
SEEDS = (101, 202, 303)
PRIMARY = "growing64"
OUT = RUNS / "final_exam"
BATCH = 24
ALPHA, PRIOR = .5, 10.


class Locked(RuntimeError):
    """The required complete cohort is unavailable or inconsistent."""


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def complete(path, manifest, manifest_sha, *, primary):
    """Check training stages and the final state, before requesting any held-out data."""
    ident = path.stem.removesuffix("_s4")
    kind, seed = ident.rsplit("_", 1)
    seed = int(seed)
    notes = {}
    for stage in STAGES:
        meta = path.with_name(f"{ident}_s{stage}.json")
        raw = meta.read_bytes()
        notes[meta.name] = hashlib.sha256(raw).hexdigest()
        m = json.loads(raw)
        cfg = m["settings"]
        depth = cfg["fixed_depth"] or 2 * stage
        if (m["kind"], m["seed"], m["stage"], m["width"], m["depth"]) != (
                kind, seed, stage, cfg["width"], depth):
            raise Locked(f"Inconsistent identity in {meta.name}")
        expected = manifest["parts"][f"train_{stage}"]["tokens"]
        if (cfg["limit"] is not None or m["targets"] != expected
                or m["history"][-1]["tokens"] != expected or m["steps"] != m["history"][-1]["step"]
                or m["validation"]["targets"] != manifest["parts"][f"val_{stage}"]["tokens"]
                or m["sha256"]["manifest.json"] != manifest_sha):
            raise Locked(f"Incomplete stage or mismatched corpus in {meta.name}")
        if primary and (cfg["width"] != 64 or cfg["fixed_depth"] != 0 or cfg["final_only"]
                        or cfg["batch"] != BATCH or cfg["tag"] != PRIMARY):
            raise Locked(f"Unexpected primary settings in {meta.name}")
    blob = path.read_bytes()
    state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    if any(state[k] != m[k] for k in ("kind", "seed", "width", "depth", "stage")):
        raise Locked(f"Checkpoint mismatch in {path.name}")
    if path.parent.name == 'tied64':
        from .tied_lm import TiedLM
        src = json.loads((path.parent/'sources.json').read_text())
        if src['tied_lm.py'] != sha(ROOT/'tied_lm.py'):
            raise Locked('Tied language source changed')
        net = TiedLM(kind, m["width"], m["depth"]).eval()
    else:
        net = ProgressiveLM(kind, m["width"], m["depth"]).eval()
    net.load_state_dict(state["weights"], strict=True)
    if (sum(p.numel() for p in net.parameters()) != m["parameters"]
            or not torch.all(net.gain == 1)
            or any(not torch.isfinite(v).all() for v in net.state_dict().values())
            or (net.kind != "signed" and any(p.min() < 0 for p in net.parameters()))):
        raise Locked(f"Invalid final weights in {path.name}")
    return net, dict(group=path.parent.name, model=kind, seed=seed, width=m["width"], depth=m["depth"],
                     parameters=m["parameters"], final_only=cfg["final_only"], fixed_depth=cfg["fixed_depth"],
                     checkpoint_sha256=hashlib.sha256(blob).hexdigest(), stage_sha256=notes)


def unlock(manifest, manifest_sha, groups):
    required = [RUNS / PRIMARY / f"{k}_{seed}_s4.pt" for k in KINDS for seed in SEEDS]
    missing = [p.stem for p in required if not (p.is_file() and p.with_suffix(".json").is_file())]
    if missing:
        raise Locked(f"Waiting for {len(missing)} of 12 final checkpoints and reports. "
                     + ", ".join(missing))
    models = [complete(p, manifest, manifest_sha, primary=True) for p in required]
    names = {PRIMARY}
    for arg in groups:
        folder = Path(arg)
        if not folder.is_dir():
            folder = RUNS / folder
        final = sorted(folder.glob("*_s4.pt"))
        if not final or folder.name in names:
            raise Locked(f"Expected a distinct group with final checkpoints in {folder}")
        names.add(folder.name)
        models.extend(complete(p, manifest, manifest_sha, primary=False) for p in final)
    return models


def inputs(manifest, manifest_sha):
    # Called only after unlock has validated every final checkpoint.
    hashes = {"manifest.json": manifest_sha}
    for name in ["tokenizer.json"] + [f"{split}_{i}.{ext}" for split in ("train", "test")
                                      for i in STAGES for ext in ("bin", "jsonl")]:
        hashes[name] = sha(loader.DATA / name)
        if hashes[name] != manifest["sha256"][name]:
            raise ValueError(f"Data changed since build in {name}")
    sources = [Path(__file__), Path(loader.__file__), ROOT/"progression.py", ROOT/"network.py", ROOT/"tied_lm.py"]
    return dict(data_sha256=hashes, source_sha256={p.name: sha(p) for p in sources},
                torch=str(torch.__version__), numpy=np.__version__, batch=BATCH, context=128,
                unigram_alpha=ALPHA, previous_token_prior_mass=PRIOR)


class Counts:
    """Smoothed training frequencies. BOS is input-only, EOS is a real target."""

    def __init__(self, batches, vocab=VOCAB):
        pairs = np.zeros((vocab, vocab), dtype=np.int32)
        for x, y in batches:
            keep = y != loader.IGNORE
            np.add.at(pairs, (x[keep], y[keep]), 1)
        self.pairs = pairs
        total = pairs.sum(axis=0, dtype=np.int64)
        self.tokens = int(total.sum())
        self.uni = (total + ALPHA) / (self.tokens + ALPHA * vocab)
        self.den = pairs.sum(axis=1, dtype=np.int64) + PRIOR
        self.best = np.concatenate([(block + PRIOR * self.uni).argmax(1)
                                    for block in np.array_split(pairs, min(vocab, 32))])

    def score(self, previous, gold, conditional):
        x, y = previous.numpy(), gold.numpy()
        prob = self.uni[y]
        top = self.uni.argmax()
        if conditional:
            prob = (self.pairs[x, y] + PRIOR * prob) / self.den[x]
            top = self.best[x]
        return -np.log(prob), top == y


def summary(parts):
    """Pool sufficient statistics, then exponentiate the token-weighted mean."""
    def collect(records):
        n = sum(s["tokens"] for s in records)
        loss = math.fsum(s["nll"] for s in records)
        hits = sum(s["correct"] for s in records)
        return dict(tokens=n, nll=loss, correct=hits, ce=loss/n if n else None,
                    ppl=math.exp(loss/n) if n else None, accuracy=hits/n if n else None)
    prose = collect([s["prose"] for s in parts])
    exercises = collect([s["exercises"] for s in parts])
    return dict(all=collect([prose, exercises]), prose=prose, exercises=exercises)


@torch.inference_mode()
def score_stage(batches, *, net=None, counts=None, conditional=False):
    """Compute token losses for a frozen final exit or either frequency baseline."""
    if (net is None) == (counts is None):
        raise ValueError("Supply exactly one scorer")
    if net is not None:
        net.eval()
    sums = {key: dict(tokens=0, nll=0., correct=0) for key in ("prose", "exercises")}
    for x, y, lm in batches:
        keep = y != loader.IGNORE
        gold = y[keep]
        if counts is None:
            hidden, _ = net.encode(x)
            logits = net.logits(hidden[-1][keep])
            loss = F.cross_entropy(logits, gold, reduction="none").double().numpy()
            hits = (logits.argmax(-1) == gold).numpy()
        else:
            loss, hits = counts.score(x[keep], gold, conditional)
        if loss.shape != tuple(lm.shape) or not np.isfinite(loss).all():
            raise ArithmeticError("Invalid losses or target mask")
        for name, selected in (("prose", lm.numpy()), ("exercises", ~lm.numpy())):
            sums[name]["tokens"] += int(selected.sum())
            sums[name]["nll"] += float(loss[selected].sum())
            sums[name]["correct"] += int(hits[selected].sum())
    return summary([sums])


def evaluate(parts, **kwargs):
    stages = {str(i): score_stage(batches, **kwargs) for i, batches in parts.items()}
    return dict(stages=stages, aggregate=summary(list(stages.values())))


def cached(context, checkpoint, compute):
    key = hashlib.sha256(json.dumps([context, checkpoint], sort_keys=True).encode()).hexdigest()
    path = OUT / "cache" / f"{key}.json"
    if path.exists():
        entry = json.loads(path.read_text())
        if entry["key"] == key:
            return entry["scores"]
    scores = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, dict(key=key, scores=scores))
    return scores


def run(groups):
    manifest_file = loader.DATA / "manifest.json"
    manifest, manifest_sha = json.loads(manifest_file.read_text()), sha(manifest_file)
    models = unlock(manifest, manifest_sha, groups)
    context = inputs(manifest, manifest_sha)
    parts, counts = {}, None

    def measure(*, net=None, conditional=False):
        nonlocal counts
        if not parts:
            for stage in STAGES:
                parts[stage] = dataset(stage, "test", BATCH)
        if net is not None:
            return evaluate(parts, net=net)
        if counts is None:
            counts = Counts(batch for stage in STAGES for batch in
                            loader.batches(stage, "train", batch_size=256, context=128))
            if counts.tokens != manifest["totals"]["train"]["tokens"]:
                raise ValueError("Training count disagrees with corpus")
        return evaluate(parts, counts=counts, conditional=conditional)

    def record(meta, key, compute):
        result = cached(context, key, compute)
        for stage in STAGES:
            if result["stages"][str(stage)]["all"]["tokens"] != manifest["parts"][f"test_{stage}"]["tokens"]:
                raise ValueError("Test count disagrees with corpus")
        print(meta["group"], meta["model"], meta.get("seed", ""), "PPL",
              round(result["aggregate"]["all"]["ppl"], 4), flush=True)
        return dict(**meta, **result)

    rows = [record(dict(group="baseline", model=name), name,
                   lambda: measure(conditional=name == "previous-token"))
            for name in ("unigram", "previous-token")]
    for net, info in models:
        rows.append(record(info, info["checkpoint_sha256"], lambda: measure(net=net)))
    report = dict(inputs=context, train_tokens=manifest["totals"]["train"]["tokens"], results=rows)
    write_json(OUT / "results.json", report)
    md = OUT / "README.md"
    md.write_text(markdown(report))
    print(md)


def markdown(report):
    rows = report["results"]
    lines = ["# Final next-token exam", "",
             "Each row uses one frozen stage-four checkpoint and its last layer on all four test stages. "
             "The two frequency baselines see the same training targets. Added groups are exploratory. "
             "All losses are in nats per token. Perplexity is the exponential of total negative log likelihood "
             "divided by total scored tokens. Lower is better.", "",
             "| Test stage | Tokens | Prose | Exercises |", "|---|---:|---:|---:|"]
    stages = {**rows[0]["stages"], "All": rows[0]["aggregate"]}
    for stage, groups in stages.items():
        counts = [f"{groups[k]['tokens']:,}" for k in ("all", "prose", "exercises")]
        lines.append("| " + " | ".join([stage] + counts) + " |")
    header = ["| Group | Model | Seed | CE | PPL | Prose CE | Prose PPL | Exercise CE | Exercise PPL | Accuracy |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for stage in ("All", *map(str, STAGES)):
        title = "Combined results" if stage == "All" else f"Test stage {stage}"
        lines.extend(["", f"## {title}", "", *header])
        for row in rows:
            score = row["aggregate"] if stage == "All" else row["stages"][stage]
            fields = [row["group"], row["model"], str(row.get("seed", "–"))]
            for key in ("all", "prose", "exercises"):
                fields.extend([f"{score[key]['ce']:.5f}", f"{score[key]['ppl']:.4f}"])
            fields.append(f"{score['all']['accuracy']:.3%}")
            lines.append("| " + " | ".join(fields) + " |")
    lines.extend(["", "## Scoring rules", "",
                  "We use the validation loader’s 128-token contexts, teacher forcing, and target masks. "
                  "Overlapping story prefixes and padding carry no loss. Prose includes records in LM mode. "
                  "Exercises include complete question and writing records, including their prompts. "
                  "Token accuracy measures next-token prediction across all text. It does not measure solved exercises.", "",
                  f"The baselines count {report['train_tokens']:,} training targets. "
                  "Each record starts with BOS as input and ends with a scored EOS. "
                  f"The unigram adds {ALPHA} to each vocabulary count. For a given previous token the conditional "
                  f"model adds {PRIOR:g} pseudo-observations distributed according to that unigram. "
                  "An unseen previous token therefore uses the unigram distribution.", "",
                  "[Full precision results and hashes](results.json) · [Scoring code](../../final_exam.py)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="append", default=[], metavar="PATH",
                        help="Add all complete stage-four models in a directory or run tag. Repeatable.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    try:
        run(args.group)
    except Locked as e:
        parser.exit(2, f"Final exam locked. {e}\n")


if __name__ == "__main__":
    main()
