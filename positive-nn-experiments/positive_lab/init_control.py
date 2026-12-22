"""Single-thread 2 x 2 initialization comparison. See INIT_CONTROL.md."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import hashlib
import inspect
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, median
import time
from unittest.mock import patch

import torch

from . import scope as s, word_units as w
from .network import unit

OUT = s.RUNS / "init_control"
SEEDS = (401, 419, 431, 443, 457)
RING = 230503
INITS = ("dense", "sparse")
RULES = ("projected", "free")
SIZES = (8, 4)
IDS = frozenset(w.NOUN_IDS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


@torch.no_grad()
def initialize(seed, init):
    require(init in INITS, "Unknown initialization")
    net = s.create("positive_sentence", seed)
    if init == "dense":
        rng = torch.Generator().manual_seed(seed)
        for p in (net.key, net.value, net.read):
            p.copy_(torch.randn(p.shape, generator=rng).abs())
        net.project()
    return net.eval()


def paired(start, rule):
    require(rule in RULES, "Unknown update rule")
    net = deepcopy(start)
    net.positive = rule == "projected"
    return net


def fingerprint(net):
    h = hashlib.sha256()
    for k, v in net.state_dict().items():
        h.update(k.encode())
        h.update(v.contiguous().numpy().tobytes())
    return h.hexdigest()


def weight_info(net):
    matrices = {}
    for name in ("key", "value", "read"):
        p = getattr(net, name).detach()
        require(p.isfinite().all(), "Nonfinite matrix")
        torch.testing.assert_close(p.norm(dim=0), torch.ones(p.size(1)), rtol=0, atol=2e-6)
        matrices[name] = dict(n=p.numel(), negative=int((p<0).sum()), minimum=float(p.min()))
    for p in (net.strength, net.priority):
        require(((p >= .001) & (p <= 4.)).all(), "Unbounded scalar")
    total = sum(m["negative"] for m in matrices.values())
    require(not net.positive or total == 0, "Negative projected weight")
    return dict(matrices=matrices, negative=total, entries=sum(m["n"] for m in matrices.values()))


def check_ring(old):
    rules = s.d.pairs()
    require(s.d.PAIR_SEED == RING and Counter(rules.values()) == {"train":250, "val":25, "test":25},
            "Invalid fresh ring")
    test = {p for p, part in rules.items() if part == "test"}
    require(not test & old, "Previous reserved pairs overlap fresh test")
    return {tuple(sorted(s.d.INDEX[word] for word in p)): part for p, part in rules.items()}


def audit_batches(batches, split, rules):
    seen = set()
    n = 0
    digest = hashlib.sha256()
    for x, ns, y in batches:
        for v in (x, ns, y):
            digest.update(v.numpy().tobytes())
        for row, length in zip(x.tolist(), ns.tolist(), strict=True):
            words = sorted(IDS.intersection(row[:length]))
            pairs = list(combinations(words, 2))
            if split == "train":
                require(2 <= len(words) <= 3 and all(rules[p]=="train" for p in pairs),
                        "Reserved training pair")
            else:
                require(len(words)==3 and sorted(rules[p] for p in pairs) == sorted([split,"train","train"]),
                        "Unexpected evaluation pair set")
            seen.update(p for p in pairs if rules[p] == split)
            n += 1
    require(seen == {p for p, v in rules.items() if v == split}, "Partial pair coverage")
    require(n == (99900 if split == "train" else 2700), "Incomplete prompts")
    return dict(examples=n, unique_partition_pairs=len(seen), sha256=digest.hexdigest())


def fit(start, rule, seed, batches, deadline):
    net = paired(start, rule)
    before = fingerprint(net)
    require(before == fingerprint(start), "Unequal start")
    arm = "positive_sentence" if net.positive else "signed_sentence"
    with patch.object(s, "create", return_value=net):
        net, history = s.fit(arm, seed, batches, deadline)
    require(fingerprint(start)==before, "Shared initial state was modified")
    return net, history


def training_sources():
    funcs = (initialize, paired, fingerprint, weight_info, check_ring, audit_batches, fit, train)
    signature = hashlib.sha256("".join(inspect.getsource(f) for f in funcs).encode()).hexdigest()
    return {**s.sources(), "training_code":signature, "INIT_CONTROL.md":s.digest(s.ROOT/"INIT_CONTROL.md")}


def train(rules, deadline):
    sources = training_sources()
    for seed in SEEDS:
        batches, tokens = s.train_batches(seed)
        require(tokens == 2097576, "Unexpected token budget")
        audit = audit_batches(batches, "train", rules)
        for init in INITS:
            start = initialize(seed, init)
            require(weight_info(start)["negative"]==0, "Signed initial values")
            for rule in RULES:
                name = f"{init}_{rule}_{seed}"
                pt, meta = OUT/f"{name}.pt", OUT/f"{name}.json"
                identity = dict(seed=seed, init=init, rule=rule, initial_sha256=fingerprint(start),
                                sources=sources, ring=RING, order=audit, tokens=tokens)
                if pt.exists() or meta.exists():
                    require(pt.is_file() and meta.is_file(), f"Partial checkpoint {name}")
                    rec = json.loads(meta.read_text())
                    require(all(rec[k] == v for k,v in identity.items()) and s.digest(pt)==rec["sha256"],
                            f"Changed checkpoint {name}")
                    print("verified", name, flush=True)
                    continue
                t0 = time.monotonic()
                net, history = fit(start, rule, seed, batches, deadline)
                require(history[-1]["step"]==1561, "Missing updates")
                tmp = pt.with_suffix(".part")
                torch.save(net.state_dict(), tmp)
                tmp.replace(pt)
                rec = dict(**identity, seconds=time.monotonic()-t0, history=history, sha256=s.digest(pt),
                           weights=weight_info(net))
                s.write_json(meta, rec)
                print("trained", name, round(rec["seconds"],2), "seconds, negative entries",
                      rec["weights"]["negative"], flush=True)


def unlock():
    sources = training_sources()
    models = {}
    for seed in SEEDS:
        order = None
        for init in INITS:
            start = initialize(seed, init)
            for rule in RULES:
                name = f"{init}_{rule}_{seed}"
                pt, meta = OUT/f"{name}.pt", OUT/f"{name}.json"
                require(pt.is_file() and meta.is_file(), f"Missing checkpoint {name}")
                rec = json.loads(meta.read_text())
                require((seed, init, rule) == (rec["seed"], rec["init"], rec["rule"])
                        and rec["ring"]==RING and rec["sources"]==sources and rec["sha256"]==s.digest(pt)
                        and rec["history"][-1]["step"] == 1561 and rec["initial_sha256"]==fingerprint(start),
                        f"Run provenance mismatch {name}")
                if order is None:
                    order = rec["order"]
                require(rec["order"] == order, "Minibatch mismatch")
                net = paired(start, rule)
                net.load_state_dict(torch.load(pt, map_location="cpu", weights_only=True))
                require(weight_info(net) == rec["weights"], "Weight mismatch")
                models[name] = start, net, rec
    require(len(models)==20, "Incomplete cohort")
    return models


def passes_floor(clean, target):
    return (100*clean["correct"] >= 95*clean["prompts"] and
            100*clean["scenes"] >= 90*clean["n_scenes"] and
            100*target["clean"] >= 95*target["n"])


def column_stats(net, choice):
    """Energy of the value column read for a noun, separate from actual weighted reads."""
    sq = net.value[:, choice["token"]].detach().double().square()
    shares = sq / sq.sum()
    return dict(selected=float(shares[choice["selected"]].sum()),
                control=float(shares[choice["control"]].sum()),
                maximum=float(shares.topk(choice["k"]).values.sum()))


def perturbation(read, coords, target):
    masked = read.clone()
    masked[:, coords] = 0
    dist = (unit(read)-unit(masked)).double().norm(dim=1)
    return dict(all=float(dist.mean()), target=float(dist[target].mean()), other=float(dist[~target].mean()))


def pooled(rows):
    agg = w.summarize(rows)
    agg.update(qualified=sum(r["qualified"] for r in rows),
               qualified_close=sum(r["qualified"] and r["imbalance"] <= .10 for r in rows))
    for phase in ("initial", "final"):
        agg[phase] = {k:mean(row[phase][k] for row in rows) for k in ("selected","control","maximum")}
    for mask in ("selected", "control"):
        agg[mask+"_distortion"] = {k:mean(row[mask+"_distortion"][k] for row in rows)
                                   for k in ("all","target","other")}
    return agg


@torch.inference_mode()
def evaluate(name, start, net, rec, selections, batches):
    import numpy as np
    read, logits = w.features(net, batches)
    edited = w.edits(read, net.read, logits, selections)
    pred = logits.argmax(1)
    clean, original, _ = s.assess(net, batches, 3)
    require(pred.equal(original), "Incorrect clean read replay")
    ids = torch.cat([torch.nn.functional.pad(x, (0, s.d.MAX_LENGTH-x.size(1))) for x, _, _ in batches])
    labels = torch.cat([y for _, _, y in batches])
    rows = w.evaluate_masks(selections, edited, pred, labels, ids)
    for row in rows:
        row["floor"] = passes_floor(clean, row["treatment"]["target"])
        row["qualified"] = row["selective"] and row["floor"]
        row["initial"] = column_stats(start, row)
        row["final"] = column_stats(net, row)
        for key in ("selected", "control"):
            row[key+"_distortion"] = perturbation(read, row[key], labels == row["token"])
    stats = {str(k): pooled([row for row in rows if row["k"]==k]) for k in SIZES}
    for result in stats.values():
        require([result["pooled"]["treatment"][g]["n"] for g in ("target","other","absent")]
                == [2700, 64800, 59400], "Incorrect denominators")
    path = OUT/f"{name}_predictions.npz"
    predictions = torch.stack([torch.stack([pair[0][0], pair[1][0]]) for pair in edited])
    np.savez_compressed(path, clean=pred.byte().numpy(), labels=labels.byte().numpy(),
                        edits=predictions.byte().numpy())
    return dict(arm=rec["init"]+"_"+rec["rule"], seed=rec["seed"], clean=clean,
                checkpoint_sha256=rec["sha256"], initial_sha256=rec["initial_sha256"],
                predictions=path.name, predictions_sha256=s.digest(path),
                weights=rec["weights"], initial_weights=weight_info(start),
                summary=stats, nouns=rows)


def aggregate(results):
    summary = {}
    for init in INITS:
        for rule in RULES:
            arm = f"{init}_{rule}"
            subset = [r for r in results if r["arm"]==arm]
            require(sorted(r["seed"] for r in subset)==list(SEEDS), "Incomplete cohort")
            summary[arm] = dict(clean=mean(r["clean"]["correct"]/r["clean"]["prompts"] for r in subset),
                                scenes=mean(r["clean"]["scenes"]/r["clean"]["n_scenes"] for r in subset),
                                min_clean=min(r["clean"]["correct"]/r["clean"]["prompts"] for r in subset),
                                min_scenes=min(r["clean"]["scenes"]/r["clean"]["n_scenes"] for r in subset),
                                negatives=[r["weights"]["negative"] for r in subset],
                                entries=subset[0]["weights"]["entries"])
            for k in SIZES:
                matched = [r for run in subset for r in run["nouns"] if r["k"]==k]
                stats = pooled(matched)
                counts = {}
                for noun in w.NOUNS:
                    group = [r for r in matched if r["noun"]==noun]
                    require(len(group)==5, "Missing noun")
                    counts[noun] = dict(raw=sum(r["selective"] for r in group),
                                        floor=sum(r["floor"] for r in group),
                                        qualified=sum(r["qualified"] for r in group),
                                        close=sum(r["qualified"] and r["imbalance"]<=.1 for r in group))
                stats["by_noun"] = counts
                stats["repeated"] = {key:[n for n,v in counts.items() if v[key]>=4]
                                     for key in ("raw","floor","qualified","close")}
                summary[arm][str(k)] = stats
    return summary


@torch.inference_mode()
def score(rules):
    models = unlock()
    val = list(s.prior.pack(s.d.cases(split="val")["brief3"],128))
    splits = dict(validation=audit_batches(val, "val", rules))
    labels = torch.cat([y for _, _, y in val])
    selections = {name:w.rank_masks(w.features(net,val)[0], labels, sizes=SIZES)
                  for name, (_,net,_) in models.items()}
    test = list(s.prior.pack(s.d.cases(split="test")["brief3"],128))
    splits["test"] = audit_batches(test,"test",rules)
    records = []
    for name, (start,net,rec) in models.items():
        record = evaluate(name, start, net, rec, selections[name], test)
        records.append(record)
        print(name, "complete", record["clean"]["scenes"], "qualified 8,4",
              *(record["summary"][str(k)]["qualified"] for k in SIZES), flush=True)
    report = dict(summary=aggregate(records), records=records, ring_seed=RING, seeds=SEEDS, splits=splits,
                  primary=8, torch=str(torch.__version__), sources={**training_sources(),
                  "word_units.py":s.digest(Path(w.__file__)), "init_control.py":s.digest(Path(__file__))})
    s.write_json(OUT/"results.json", report)
    (OUT/"README.md").write_text(markdown(report))


def markdown(report):
    summary = report["summary"]
    counts = [len(summary["dense_"+rule]["8"]["repeated"]["qualified"]) for rule in RULES]
    lines = ["# Does keeping the weights nonnegative change word selectivity?", "",
             f"**With dense positive starts, {counts[0]}/25 nouns passed under projection and {counts[1]}/25 under free updates.** "
             f"The difference was {counts[0]-counts[1]:+d} nouns. The primary test removed eight of 48 coordinates "
             "and required a pass in at least four of five seeds. This mask size was a follow-up to a secondary result "
             "in the [earlier audit](../../WORD_UNITS.md). We froze it for [this fresh comparison](../../INIT_CONTROL.md).", "",
             "All four cells used the same sentence memory and the same example order within each seed. "
             "Each projected and free pair started with identical parameters. Projected training floored matrix entries "
             "before column normalization. Free training allowed negative entries. Both kept scalar bounds. "
             "Dense uses absolute Gaussian entries. Sparse uses the earlier 12% random base density with a positive "
             "background and a boosted entry per column. Both start positive.", "",
             "## Clean performance and negative weights", "",
             "Each seed uses all 2,700 questions across 450 three-owner scenes. A complete scene requires six correct "
             "answers. Negative counts cover the final key, value and decoder matrices, with 8,928 entries per run.", "",
             "| Cell | Mean accuracy | Lowest accuracy | Mean complete scenes | Lowest scenes | Negative entries, min–max |",
             "|---|---:|---:|---:|---:|---:|"]
    for arm, row in summary.items():
        n = row["negatives"]
        lines.append(f"| {arm} | {row['clean']:.2%} | {row['min_clean']:.2%} | {row['scenes']:.2%} | "
                     f"{row['min_scenes']:.2%} | {min(n):,}–{max(n):,} |")
    lines.extend(["", "## Which words depend on the selected coordinates?", "",
                  "A pass needs a recall drop of at least 50 percentage points, at most 5 points lost on other answers "
                  "and at least 25 points more recall loss than under disjoint matched removal. "
                  "The clean floor additionally requires 95% prompt accuracy, 90% complete scenes and 95% noun recall. "
                  "The last three columns count nouns repeating in four or more seeds. Close also requires a control "
                  "mismatch of at most 10% in those runs. Drops are percentage points averaged equally over nouns and seeds.", "",
                  "| Cell | Removed | Target drop | Control drop | Other drop | Control other | Raw | With floor | Also close |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for k in SIZES:
        for arm, row in summary.items():
            t = row[str(k)]
            vals = [100*t[cond][g]["drop"] for g in ("target","other") for cond in ("treatment","matched")]
            lines.append(f"| {arm} | {k} | " + " | ".join(f"{v:+.2f}" for v in vals) + " | "
                         + " | ".join(str(len(t["repeated"][key])) for key in ("raw","qualified","close")) + " |")
    lines.extend(["", "## How concentrated was the value vector?", "",
                  "The first two columns of percentages use the **same final validation-selected indices** at both times. "
                  "The next two give each noun column’s own largest possible share of squared magnitude for that many "
                  "coordinates at each time. These are column measurements. Retrieval also mixes other values.", "",
                  "| Cell | Removed | Selected at start | Selected at end | Best at start | Best at end | Control at end |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for k in SIZES:
        for arm, row in summary.items():
            a,b = row[str(k)]["initial"],row[str(k)]["final"]
            lines.append(f"| {arm} | {k} | {a['selected']:.2%} | {b['selected']:.2%} | {a['maximum']:.2%} | "
                         f"{b['maximum']:.2%} | {b['control']:.2%} |")
    lines.extend(["", "## Control quality and size of the edit", "",
                  "Controls match validation mean squares pooled across prompts. Mismatch divides total absolute "
                  "differences by the average energy of the two sets. Energy lost uses target test prompts. "
                  "Movement is the mean Euclidean change in the normalized read vector across all prompts. "
                  "A close pooled match can still disturb a specific target much less.", "",
                  "| Cell | Removed | Median mismatch | Close / 125 | Energy lost | Control lost | Movement | Control movement |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for k in SIZES:
        for arm, row in summary.items():
            t = row[str(k)]
            lines.append(f"| {arm} | {k} | {t['imbalance_median']:.2%} | {t['close']} | "
                         f"{t['treatment']['target']['energy_fraction']:.2%} | {t['matched']['target']['energy_fraction']:.2%} | "
                         f"{t['selected_distortion']['all']:.3f} | {t['control_distortion']['all']:.3f} |")
    lines.extend(["", "## Paired seeds", "",
                  "Each cell gives the number of qualifying nouns out of 25, including the clean floor. "
                  "Differences are projected minus free within each initialization.", "",
                  "| Seed | Removed | Dense projected | Dense free | Difference | Sparse projected | Sparse free | Difference |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    by_id = {(r["arm"],r["seed"]):r for r in report["records"]}
    for k in SIZES:
        for seed in SEEDS:
            cols = []
            for init in INITS:
                p,f = [by_id[init+"_"+rule,seed]["summary"][str(k)]["qualified"] for rule in RULES]
                cols.extend([str(p),str(f),f"{p-f:+d}"])
            lines.append(f"| {seed} | {k} | " + " | ".join(cols) + " |")
    lines.extend(["", "## Interpretation limits", "",
                  "This design varies the starting distribution and the use of a projection. It builds in sentence boundaries, "
                  "a name at the end of the question and separate address, content and readout matrices. A coordinate set "
                  "can help transmit a token to its decoder without representing an independent concept. The selected sets "
                  "can overlap across nouns. Distribution, hard clipping and orientation affect coordinate concentration. "
                  "Five seeds share the same test scenes.", "",
                  "All 20 checkpoints were trained locally before evaluation. No older checkpoint was reused. "
                  "Each prediction archive contains clean predictions, labels and edited predictions in the corresponding "
                  "JSON noun-row order, with selected and control masks on its second axis.", "",
                  "[Plan](../../INIT_CONTROL.md) · [Implementation](../../init_control.py) · [All per-noun effects and hashes](results.json)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run", action="store_true", help="Train missing models and evaluate the complete cohort")
    action.add_argument("--score", action="store_true", help="Require all saved models and evaluate only")
    parser.add_argument("--deadline", type=int, help="Training cutoff as UNIX seconds")
    args = parser.parse_args()
    if args.run and args.deadline is None:
        parser.error("--run needs a training deadline")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    old = {pair for src in (s.d, s.d.base) for pair, k in src.pairs().items() if k!="train"}
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/".lock").open("a") as lock, patch.object(s.d,"PAIR_SEED",RING):
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        rules = check_ring(old)
        if args.run:
            train(rules,args.deadline)
        score(rules)


if __name__ == "__main__":
    main()
