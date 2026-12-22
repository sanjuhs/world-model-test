"""Validation-ranked retrieval coordinate interventions. See WORD_UNITS.md."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median

import torch

from . import scope
from .network import unit

OUT = scope.RUNS / "word_units"
ARMS = ("positive_sentence", "signed_sentence")
SEEDS = (331, 347, 359, 373, 389)
SIZES = (4, 1, 8, 12)
NOUNS = tuple(scope.d.NOUNS)
NOUN_IDS = tuple(scope.d.INDEX[n] for n in NOUNS)
SUMMARY = scope.OUT / "summary.json"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sources():
    return {**scope.sources(), **{p.name: scope.digest(p)
            for p in (Path(__file__), scope.ROOT/"WORD_UNITS.md", SUMMARY)}}


def unlock():
    require(SUMMARY.is_file(), "Waiting for the complete scope summary")
    data = json.loads(SUMMARY.read_text())
    src = scope.sources()
    require(src == data["sources"], "Scope source files changed")
    records = data["records"]
    required = {(arm, seed) for arm in scope.ARMS for seed in SEEDS}
    require(len(records) == len(required) == 40 and
            {(r["arm"], r["seed"]) for r in records} == required, "Expected 40 distinct runs")
    selected = {}
    for rec in records:
        arm, seed = rec["arm"], rec["seed"]
        path = scope.OUT / f"{arm}_{seed}.pt"
        meta = json.loads(path.with_suffix(".json").read_text())
        require(scope.digest(path) == rec["sha256"] == meta["sha256"]
                and (arm, seed) == (meta["arm"], meta["seed"])
                and meta["sources"] == src and meta["history"][-1]["step"] == (scope.d.TRAIN_SIZE+63)//64
                and rec["training_input_tokens"] == meta["training_input_tokens"] == 2097576,
                f"Scope provenance mismatch for {path.name}")
        if arm in ARMS:
            net, checked = scope.load(arm, seed, src)
            require(checked == meta and net.read.shape == (48, len(scope.d.VOCAB))
                    and net.scope == "sentence", f"Unexpected memory {path.name}")
            selected[arm, seed] = net, rec
    return selected


def match(selected, energy):
    """Minimum-cost injection on a line. An optimal matching has no crossings."""
    ordered = sorted(range(len(energy)), key=lambda j: (energy[j], j))
    chosen = set(selected)
    source = [j for j in ordered if j in chosen]
    candidates = [j for j in ordered if j not in chosen]
    k, n = len(source), len(candidates)
    require(k == len(selected) and 0 < k <= n, "Not enough distinct control coordinates")
    # cost[i,j] matches the first i sources among the first j candidates.
    cost = [[float("inf")]*(n+1) for _ in range(k+1)]
    cost[0] = [0.]*(n+1)
    take = [[False]*(n+1) for _ in range(k+1)]
    for i, a in enumerate(source, 1):
        for j, b in enumerate(candidates, 1):
            use = cost[i-1][j-1] + abs(energy[a] - energy[b])
            take[i][j] = use < cost[i][j-1]
            cost[i][j] = min(use, cost[i][j-1])
    i, j, pairs = k, n, {}
    while i:
        if take[i][j]:
            pairs[source[i-1]] = candidates[j-1]
            i -= 1
        j -= 1
    control = [pairs[a] for a in selected]
    scale = (sum(energy[x] for x in selected) + sum(energy[x] for x in control))/2
    return control, cost[k][n]/scale if scale else 0.


def rank_masks(read, labels, noun_ids=NOUN_IDS, sizes=SIZES):
    """The only supervised selection step. Inputs must be validation vectors."""
    sq = read.double().square()
    require(sq.isfinite().all(), "Invalid validation read vector")
    energy = sq.mean(0).tolist()
    selections = []
    for token in noun_ids:
        target = labels == token
        require(target.any() and (~target).any(), "Missing validation class")
        delta = sq[target].mean(0) - sq[~target].mean(0)
        order = torch.argsort(delta, descending=True, stable=True).tolist()
        for k in sizes:
            selected = order[:k]
            control, error = match(selected, energy)
            selections.append(dict(token=token, noun=scope.d.VOCAB[token], k=k, selected=selected,
                                   control=control, imbalance=error, validation_count=int(target.sum()),
                                   contrasts=delta[selected].tolist(), selected_energy=[energy[i] for i in selected],
                                   control_energy=[energy[i] for i in control]))
    return selections


def decode(read, decoder):
    return 18.*(unit(read) @ decoder)


@torch.inference_mode()
def features(net, batches):
    """Compute the same content vector as Memory.forward before unit normalization."""
    vectors, logits = [], []
    for ids, lengths, _ in batches:
        baseline, attention = net(ids, lengths)
        read = (net.value.T[ids]*attention.unsqueeze(-1)).sum(1)
        replay = decode(read, net.read)
        torch.testing.assert_close(baseline, replay, rtol=0, atol=1.e-6)
        require(baseline.argmax(1).equal(replay.argmax(1)), "Unmodified replay changed a prediction")
        vectors.append(read)
        logits.append(baseline)
    return torch.cat(vectors), torch.cat(logits)


@torch.inference_mode()
def edits(read, decoder, clean, selections, block=8):
    """Apply every mask to every row. No test labels enter this calculation."""
    require(block >= 1, "Expected positive block size")
    which = [(s["token"], s[key]) for s in selections for key in ("selected", "control")]
    energy = read.double().square()
    total = energy.sum(1)
    out = []
    for i in range(0, len(which), block):
        chunk = which[i:i+block]
        drop = torch.zeros((len(chunk), read.size(1)), dtype=torch.bool)
        for j, (_, coords) in enumerate(chunk):
            drop[j, coords] = True
        masked = read[None].masked_fill(drop[:, None, :], 0.)
        scores = decode(masked, decoder)
        require(scores.isfinite().all(), "Invalid intervened logits")
        pred = scores.argmax(-1)
        fractions = (drop.double() @ energy.T) / total.clamp_min(1.e-30)
        for j, (token, _) in enumerate(chunk):
            out.append((pred[j], fractions[j], clean[:, token].double()-scores[j, :, token].double()))
    return list(zip(out[::2], out[1::2], strict=True))


def outcomes(clean, changed, labels, masks):
    pred, removed, logit_drop = changed
    before = clean == labels
    after = pred == labels
    groups = {}
    for group, rows in masks.items():
        n = int(rows.sum())
        require(n > 0, "Empty evaluation group")
        good = int(before[rows].sum())
        now = int(after[rows].sum())
        groups[group] = dict(n=n, clean=good, edited=now, drop=(good-now)/n,
                             lost=int((rows & before & ~after).sum()),
                             gained=int((rows & ~before & after).sum()),
                             changed=int((pred[rows] != clean[rows]).sum()),
                             energy_fraction=float(removed[rows].mean()),
                             noun_logit_drop=float(logit_drop[rows].mean()))
    return groups


def selective(a, b):
    t, o, ctrl = a["target"], a["other"], b["target"]
    # Exact integer thresholds for 50, 5 and 25 percentage points.
    return (2*(t["clean"]-t["edited"]) >= t["n"] and
            20*(o["clean"]-o["edited"]) <= o["n"] and
            4*(ctrl["edited"]-t["edited"]) >= t["n"])


def evaluate_masks(selections, changed, clean, labels, ids):
    """Score only after all ablated predictions have been committed in memory."""
    records = []
    for choice, (selected, control) in zip(selections, changed, strict=True):
        target = labels == choice["token"]
        absent = ~(ids == choice["token"]).any(1)
        require(not (absent & target).any(), "Answer missing from input")
        masks = dict(target=target, other=~target, absent=absent)
        a = outcomes(clean, selected, labels, masks)
        b = outcomes(clean, control, labels, masks)
        records.append(dict(**choice, treatment=a, matched=b, selective=selective(a, b),
                            excess_drop=a["target"]["drop"]-b["target"]["drop"]))
    return records


def summarize(rows):
    """Equal noun weights for primary means. Keep pooled counts as an audit."""
    pooled = {}
    for condition in ("treatment", "matched"):
        pooled[condition] = {}
        for group in ("target", "other", "absent"):
            values = [r[condition][group] for r in rows]
            totals = {k: sum(x[k] for x in values) for k in ("n", "clean", "edited", "changed", "lost", "gained")}
            pooled[condition][group] = dict(**totals, drop=(totals["clean"]-totals["edited"])/totals["n"])
    result = dict(nouns=len(rows), pooled=pooled, selective=sum(r["selective"] for r in rows),
                  imbalance_median=median(r["imbalance"] for r in rows),
                  imbalance_max=max(r["imbalance"] for r in rows),
                  close=sum(r["imbalance"]<=.1 for r in rows),
                  selective_close=sum(r["selective"] and r["imbalance"]<=.1 for r in rows),
                  distinct_coordinates=len(set(i for r in rows for i in r["selected"])))
    for cond in ("treatment", "matched"):
        result[cond] = {}
        for g in ("target", "other", "absent"):
            cases = [r[cond][g] for r in rows]
            result[cond][g] = dict(drop=mean(c["drop"] for c in cases),
                clean_rate=mean(c["clean"]/c["n"] for c in cases),
                edited_rate=mean(c["edited"]/c["n"] for c in cases),
                changed_rate=mean(c["changed"]/c["n"] for c in cases),
                energy_fraction=mean(c["energy_fraction"] for c in cases),
                noun_logit_drop=mean(c["noun_logit_drop"] for c in cases))
    return result


def repetition(results):
    summary = {}
    for arm in ARMS:
        runs = [r for r in results if r["arm"] == arm]
        require(sorted(r["seed"] for r in runs) == list(SEEDS), "Incomplete arm")
        summary[arm] = {}
        for k in SIZES:
            batches = [r["summary"][str(k)] for r in runs]
            counts = {}
            for noun in NOUNS:
                by_noun = [x for r in runs for x in r["nouns"] if x["k"]==k and x["noun"]==noun]
                require(len(by_noun)==len(SEEDS), "Incomplete noun results")
                counts[noun] = dict(selective=sum(x["selective"] for x in by_noun),
                                    selective_close=sum(x["selective"] and x["imbalance"]<=.1 for x in by_noun))
            summary[arm][str(k)] = dict(
                by_noun=counts, reproducible=[n for n,v in counts.items() if v["selective"]>=4],
                reproducible_close=[n for n,v in counts.items() if v["selective_close"]>=4],
                close=sum(b["close"] for b in batches),
                imbalance_median=median(x["imbalance"] for r in runs for x in r["nouns"] if x["k"]==k),
                imbalance_max=max(b["imbalance_max"] for b in batches),
                **{cond: {g: {metric: mean(b[cond][g][metric] for b in batches)
                              for metric in batches[0][cond][g]} for g in ("target", "other", "absent")}
                   for cond in ("treatment", "matched")})
    return summary


@torch.inference_mode()
def analyze(net, record, selections, batches):
    read, logits = features(net, batches)
    changed = edits(read, net.read, logits, selections)
    clean = logits.argmax(1)
    counts, original, _ = scope.assess(net, batches, 3)
    require(original.equal(clean) and counts == record["scores"]["brief3"], "Clean scope replay mismatch")
    labels = torch.cat([y for _, _, y in batches])
    ids = torch.cat([torch.nn.functional.pad(x, (0, scope.d.MAX_LENGTH - x.size(1))) for x, _, _ in batches])
    rows = evaluate_masks(selections, changed, clean, labels, ids)
    summaries = {str(k): summarize([r for r in rows if r["k"] == k]) for k in SIZES}
    for s in summaries.values():
        require([s["pooled"]["treatment"][g]["n"] for g in ("target","other","absent")] ==
                [2700, 24*2700, 22*2700], "Incomplete noun coverage")
    return dict(arm=record["arm"], seed=record["seed"], checkpoint_sha256=record["sha256"],
                clean=counts, summary=summaries, nouns=rows)


def markdown(report):
    s = report["repeatability"]
    primary = [s[arm]["4"] for arm in ARMS]
    lines = ["# How much does a word depend on four coordinates?", "",
             f"**{len(primary[0]['reproducible'])} of 25 nouns** met the primary criterion in at least four "
             f"of five positive sentence runs. The signed result was **{len(primary[1]['reproducible'])} of 25**. "
             "The test concerns the content vector after retrieval, immediately before normalization and decoding. "
             "It cannot identify the mechanism that located the owner.", "",
             "For each noun and checkpoint we ranked 48 coordinates on validation by the noun’s excess mean squared "
             "activity. We removed the top four or a disjoint set matched on pooled validation activity, normalized "
             "again and predicted among all 62 words. Both edits were applied to every test prompt before using "
             "the gold answer. Each run reuses the same 2,700 questions in 450 scenes. Original predictions and "
             "complete-scene counts matched the saved scope evaluation.", "",
             "A noun qualifies if recall falls at least 50 percentage points, accuracy on other answers falls at "
             "most 5 points and recall drops at least 25 points more than with the matched edit. The additional "
             "close-match count requires the energy mismatch to be at most 10% in the same four or more runs.", "",
             "## Prediction changes", "",
             "Drops are percentage points. Each noun and each seed receives equal weight. Other includes prompts "
             "where the noun is present as a distractor. Absent excludes every scene mentioning that noun. "
             "Only the four-coordinate comparison is primary.", "",
             "| Model | Count removed | Clean recall | Target drop | Control target drop | Other drop | Control other drop | Absent drop | Repeatable | Also close |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in SIZES:
        for arm in ARMS:
            group = s[arm][str(k)]
            a, b = group["treatment"], group["matched"]
            values = [a["target"]["drop"], b["target"]["drop"], a["other"]["drop"],
                      b["other"]["drop"], a["absent"]["drop"]]
            lines.append(f"| {arm} | {k} | {a['target']['clean_rate']:.2%} | "
                         + " | ".join(f"{100*v:+.2f}" for v in values)
                         + f" | {len(group['reproducible'])}/25 | {len(group['reproducible_close'])}/25 |")
    lines.extend(["", "## Activity and control quality", "",
                  "Energy removed is the fraction of squared read magnitude removed on target prompts. Logit loss "
                  "is the mean decrease in the target word’s score. Neither alone counts as a wrong answer. "
                  "The mismatch divides summed absolute differences in validation mean squares by the average "
                  "of both sets’ totals. There are 125 noun-by-seed comparisons per row.", "",
                  "| Model | Removed | Energy removed | Control energy | Logit loss | Top word changed | Median mismatch | Worst mismatch | Close |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for k in SIZES:
        for arm in ARMS:
            group = s[arm][str(k)]
            a, b = group["treatment"]["target"], group["matched"]["target"]
            lines.append(f"| {arm} | {k} | {a['energy_fraction']:.2%} | {b['energy_fraction']:.2%} | "
                         f"{a['noun_logit_drop']:.3f} | {a['changed_rate']:.2%} | {group['imbalance_median']:.2%} | "
                         f"{group['imbalance_max']:.2%} | {group['close']}/125 |")
    lines.extend(["", "## Every seed at four coordinates", "",
                  "| Model | Seed | Target drop, pp | Control drop, pp | Other drop, pp | Qualifying nouns | Also close | Distinct coordinates used |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for row in report["records"]:
        g = row["summary"]["4"]
        a, b = g["treatment"], g["matched"]
        lines.append(f"| {row['arm']} | {row['seed']} | {100*a['target']['drop']:+.2f} | "
                     f"{100*b['target']['drop']:+.2f} | {100*a['other']['drop']:+.2f} | "
                     f"{g['selective']}/25 | {g['selective_close']}/25 | {g['distinct_coordinates']}/48 |")
    lines.extend(["", "## Which nouns repeat?", "", "Each cell gives qualifying runs out of five, followed by "
                  "the number that also pass the match check in parentheses. These counts concern four-coordinate masks.", "",
                  "| Noun | Positive | Signed |", "|---|---:|---:|"])
    for noun in NOUNS:
        vals = [p["by_noun"][noun] for p in primary]
        lines.append(f"| {noun} | " + " | ".join(f"{v['selective']} ({v['selective_close']})" for v in vals) + " |")
    lines.extend(["", "Pooled activity matching leaves decoder directions and noun-specific activity uncontrolled. "
                  "Masks can overlap across words. Coordinates have no common indexing across seeds. The signed "
                  "model also permits a joint rotation of content vectors and decoder that preserves predictions. "
                  "An effect establishes dependence on a particular readout representation in this structured task. "
                  "It cannot establish a dedicated semantic neuron or transfer to ordinary language.", "",
                  "[Frozen plan](../../WORD_UNITS.md) · [Script](../../word_units.py) · "
                  "[Per-noun scores, selected indices, controls and hashes](results.json)", ""])
    return "\n".join(lines)


@torch.inference_mode()
def run():
    models = unlock()
    initial = sources()
    validation = list(scope.prior.pack(scope.d.cases(split="val")["brief3"], 128))
    labels = torch.cat([y for _, _, y in validation])
    require(len(labels) == 2700, "Unexpected validation size")
    ranked = {key: rank_masks(features(net, validation)[0], labels) for key, (net, _) in models.items()}
    test = list(scope.prior.pack(scope.d.cases(split="test")["brief3"], 128))
    records = []
    for arm in ARMS:
        for seed in SEEDS:
            net, rec = models[arm, seed]
            result = analyze(net, rec, ranked[arm, seed], test)
            records.append(result)
            print(arm, seed, "qualifying nouns at four coordinates", result["summary"]["4"]["selective"], flush=True)
    require(sources() == initial, "Sources or scope summary changed")
    report = dict(sources=initial, torch=str(torch.__version__), case="brief3", primary=4, sizes=SIZES,
                  repeatability=repetition(records), records=records)
    lines = markdown(report)
    OUT.mkdir(exist_ok=True, parents=True)
    scope.write_json(OUT/"results.json", report)
    (OUT/"README.md").write_text(lines)
    print(OUT/"README.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, action="store_true", help="Run after all 40 scope results are saved.")
    parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        run()
    except ValueError as e:
        parser.exit(2, f"Stopped. {e}\n")


if __name__ == "__main__":
    main()
