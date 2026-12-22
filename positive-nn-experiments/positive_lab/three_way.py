"""Frozen two-destination intervention. See THREE_WAY.md. No training."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median

import torch

from curriculum import varied_owners as data
from . import varied_run as study
from .network import rms, unit

OUT = study.RUNS / "three_way"
ARMS = ("tied_B", "tied_signed")
REGIMES = ("uniform", "mixed")
SEEDS = (257, 269, 281, 293, 307)
FRAMES = ("brief", "full")
COHORT = [(arm, regime, seed) for arm in ARMS for regime in REGIMES for seed in SEEDS]
TOL = 5e-7


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sources():
    src = study.sources()
    for p in (Path(__file__), study.ROOT/"THREE_WAY.md", study.ROOT/"progression.py"):
        src[p.name] = study.digest(p)
    return src


def unlock():
    """Verify the entire cohort and load exactly the hashed bytes before data access."""
    names = [f"{a}_{r}_{s}" for a, r, s in COHORT]
    missing = [name for name in names if any(not (study.OUT/f"{name}.{ext}").is_file()
                                               for ext in ("pt", "json"))]
    require(not missing, "Incomplete cohort. Missing " + ", ".join(missing))
    expected = study.sources()
    models = {}
    for identity, name in zip(COHORT, names, strict=True):
        meta = (study.OUT/f"{name}.json").read_bytes()
        rec = json.loads(meta)
        require((rec["arm"], rec["regime"], rec["seed"]) == identity, f"Wrong identity {name}")
        require(rec["sources"] == expected, f"Changed source {name}")
        require(rec["training_input_tokens"] == 2097576
                and rec["history"][-1]["step"] == math.ceil(data.TRAIN_SIZE / 64), f"Partial run {name}")
        blob = (study.OUT/f"{name}.pt").read_bytes()
        require(hashlib.sha256(blob).hexdigest() == rec["sha256"], f"Checkpoint hash failure {name}")
        net = study.build(identity[0])
        state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
        net.load_state_dict(state, strict=True)
        require(len(net.layers) == 2 and all(b.cp and b.heads == 2 for b in net.layers)
                and sum(p.numel() for p in net.parameters() if p.requires_grad) == rec["trainable"]
                and all(t.isfinite().all() for t in state.values()), f"Invalid state {name}")
        if identity[0] == "tied_B":
            require(all(p.min() >= 0 for p in net.parameters()), f"Negative parameter {name}")
        models[identity] = (net.eval(), rec, hashlib.sha256(meta).hexdigest())
    return models


def noun_positions(ids, lengths):
    words = ids.new_tensor([data.INDEX[n] for n in data.NOUNS])
    valid = torch.arange(ids.size(1))[None, :] < lengths[:, None] - 1
    mask = torch.isin(ids, words) & valid
    require((mask.sum(1) == 3).all(), "Expected exactly three noun positions")
    slots = mask.nonzero()[:, 1].reshape(-1, 3)
    items = ids.gather(1, slots).sort(1).values
    require((items[:, 1:] != items[:, :-1]).all(), "Expected distinct nouns")
    return slots


def redirect(p, slots):
    """Choose one source across heads. Redirect its weight in each head separately."""
    require(torch.isfinite(p).all() and p.min() >= 0, "Invalid attention")
    noun_weights = p.gather(2, slots[:, None, :].expand(-1, p.size(1), -1))
    totals = noun_weights.double().sum(1)
    index = totals.argmax(1, keepdim=True)  # first occurrence wins exact ties
    source = slots.gather(1, index)
    others = slots[slots != source].reshape(-1, 2)
    src = source[:, None].expand(-1, p.size(1), -1)
    amount = p.gather(2, src)
    edits = []
    checks = []
    for target in others.unbind(1):
        dest = target[:, None, None].expand_as(src)
        q = p.scatter(2, src, 0.).scatter_add_(2, dest, amount)
        delta = q.double() - p.double()
        unchanged = delta.scatter(2, src, 0.).scatter(2, dest, 0.)
        require(unchanged.count_nonzero() == 0 and q.min() >= 0, "Unexpected edge change")
        changed_nouns = q.gather(2, slots[:, None, :].expand_as(noun_weights))
        diff = changed_nouns.double().sum(2) - noun_weights.double().sum(2)
        checks.append((delta.abs().sum(-1)/2, delta.norm(dim=-1), diff.abs()))
        edits.append(q)
    (tv_a, l2_a, mass_a), (tv_b, l2_b, mass_b) = checks
    error = torch.stack([(tv_a-tv_b).abs(), (l2_a-l2_b).abs(), mass_a, mass_b,
                         (tv_a - amount.squeeze(-1)).abs()]).amax((0, 2))
    require((error <= TOL).all(), "Unequal attention movement or changed noun mass")
    info = dict(source_position=source[:, 0], a_position=others[:, 0], b_position=others[:, 1],
                source_tie=(totals == totals.max(1, keepdim=True).values).sum(1) > 1,
                noun_mass=totals.sum(1), mass_moved=amount.double().sum((1, 2)),
                mean_head_l2=l2_a.mean(1), displacement_error=error)
    return edits, info


@torch.inference_mode()
def intervene(net, ids, lengths):
    """Label-free edits and all predictions. Keep the last real query of each row."""
    slots = noun_positions(ids, lengths)
    scores, traces = study.predict(net, ids, lengths)
    block = net.layers[1]
    require(block.cp and block.kind in ("B", "signed") and not block.training, "Expected tied evaluation")
    rows = torch.arange(ids.size(0))
    end = lengths - 1
    x = traces[0][3]
    values = x.reshape(*x.shape[:2], block.heads, -1).transpose(1, 2)
    query = x[rows, end]
    attention = traces[1][1][rows, :, end, :]
    edits, info = redirect(attention, slots)

    def replay(weights):
        mixed = (weights.unsqueeze(-2) @ values).flatten(1)
        u = rms(query + rms((mixed @ block.vo) @ block.vo.T))
        z = u @ block.up
        if block.kind == "B":
            groups = z.reshape(len(x), -1, 8).square()
            h = (groups / (.5 + groups.sum(-1, keepdim=True))).reshape_as(z)
        else:
            h = torch.relu(z)
        state = rms(u + .35*rms(h @ block.up.T))
        logits = 18. * (unit(state) @ unit(net.read.T).T)
        require(torch.isfinite(logits).all(), "Nonfinite prediction")
        return logits, mixed

    before, base = replay(attention)
    torch.testing.assert_close(before, scores, atol=5e-5, rtol=0)
    info.update(clean=scores.argmax(1), replay_error=(before-scores).abs().amax(1),
                replay_argmax_changed=before.argmax(1) != scores.argmax(1))
    for name in ("source", "a", "b"):
        info[name] = ids[rows, info[name+"_position"]]
    for name, other, weights in zip(("a", "b"), ("b", "a"), edits, strict=True):
        logits, mixed = replay(weights)
        info["prediction_"+name] = logits.argmax(1)
        info["margin_"+name] = logits[rows, info[name]] - logits[rows, info[other]]
        info["value_l2_"+name] = (mixed-base).double().norm(dim=1)
    return info


def score(info, gold):
    """First use of labels. Every prompt remains in the main denominator."""
    base, src = info["clean"], info["source"]
    a, b, pa, pb = (info[k] for k in ("a", "b", "prediction_a", "prediction_b"))
    good = base == gold
    both = (pa == a) & (pb == b)
    require(good.numel() % 6 == 0, "Incomplete three-owner scenes")
    require(((gold == a) | (gold == b) | (gold == src)).all(), "Gold word missing from scene")

    def half(left, right):
        return (left.double() + right.double()) / 2

    dest = half(pa == a, pb == b)
    rival = half(pb == a, pa == b)
    metrics = dict(destination=dest, rival=rival, contrast=dest-rival, both=both,
                   clean_accuracy=good, clean_destination=half(base == a, base == b),
                   edited_accuracy=half(pa == gold, pb == gold), unchanged=half(pa == base, pb == base),
                   newly_chosen=half((pa == a) & (base != a), (pb == b) & (base != b)),
                   same_after_both=pa == pb, source_clean=src == base, source_gold=src == gold,
                   source_tie=info["source_tie"], margin=(info["margin_a"] + info["margin_b"])/2,
                   noun_mass=info["noun_mass"], mass_moved=info["mass_moved"], head_l2=info["mean_head_l2"],
                   value_l2_a=info["value_l2_a"], value_l2_b=info["value_l2_b"])

    def summarize(mask):
        count = int(mask.sum())
        return dict(prompts=count, **{k: float(v[mask].double().mean()) if count else None
                                     for k, v in metrics.items()})

    return dict(**summarize(torch.ones_like(good)), scenes=len(good)//6, correct=int(good.sum()),
                complete=int(good.view(-1, 6).all(1).sum()), both_complete=int(both.view(-1, 6).all(1).sum()),
                clean_correct=summarize(good), clean_wrong=summarize(~good),
                max_displacement_error=float(info["displacement_error"].max()),
                max_replay_error=float(info["replay_error"].max()),
                replay_argmax_changes=int(info["replay_argmax_changed"].sum()))


@torch.inference_mode()
def evaluate(net, rows):
    batches, answers = [], []
    for ids, lengths, y in study.pack(rows, 128):
        batches.append(intervene(net, ids, lengths))
        answers.append(y)
    info = {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
    return score(info, torch.cat(answers)), info


def write_rows(stream, frame, rows, info):
    labels = {"clean", "source", "a", "b", "prediction_a", "prediction_b"}
    columns = {k: tensor.tolist() for k, tensor in info.items()}
    for i, (tokens, y) in enumerate(rows):
        obj = dict(frame=frame, scene=i//6, reversed_order=i%6 >= 3, query=i%3,
                   text=data.decode(tokens), answer=data.VOCAB[y])
        obj.update({k: data.VOCAB[v[i]] if k in labels else v[i] for k, v in columns.items()})
        stream.write((json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n").encode())


def report(records):
    grouped = []
    for arm in ARMS:
        for regime in REGIMES:
            batch = [r for r in records if r["arm"] == arm and r["regime"] == regime]
            require([r["seed"] for r in batch] == list(SEEDS), "Incomplete seed list")
            for frame in FRAMES:
                group = [r["frames"][frame] for r in batch]
                stats = {k: median(s[k] for s in group) for k in group[0] if isinstance(group[0][k], (float, int))}
                grouped.append(dict(arm=arm, regime=regime, frame=frame, medians=stats))
    return grouped


def markdown(records, summary):
    def row(arm, regime, frame, seed, s):
        metrics = ("clean_accuracy", "source_gold", "destination", "rival", "contrast", "both", "unchanged")
        shown = " | ".join(f"{100*s[k]:.2f}" for k in metrics)
        return f"| {arm} | {regime} | {frame} | {seed} | {shown} |"

    def table():
        return ["| Model | Training | Query | Seed | Clean | Source right | Destination | Rival | Gap, pp | Both | Unchanged |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]

    m = next(g["medians"] for g in summary if (g["arm"], g["regime"], g["frame"])
             == ("tied_B", "mixed", "brief"))
    lines = ["# Does the output follow the attention destination?", "",
             f"For tied B with mixed training on the unseen brief question, the median destination advantage "
             f"was **{100*m['contrast']:+.2f} percentage points**. The median fraction of prompts following "
             f"both destinations was {m['both']:.2%}.", "",
             "Every checkpoint sees 2,700 prompts per frame, including initial errors. Each of 450 shared scenes "
             "asks about three owners in both clause orders. Both edits move the highest-attended noun’s entire "
             "weight in each head to another noun while preserving total noun attention. The two destinations "
             "are the remaining nouns in text order. Only the final query in layer two changes.", "",
             "Clean is initial accuracy. Source right means the chosen source equals the answer. Destination "
             "counts edits predicting the receiving noun. Rival counts edits predicting the other destination. "
             "Gap subtracts rival from destination within each seed. Both requires both edits to predict their "
             "respective destinations. Unchanged counts edits keeping the original top word.", "",
             "## Five-seed medians", "",
             "All rates are percentages. The gap uses percentage points. Each column is summarized independently.", "",
             *table()]
    for group in summary:
        lines.append(row(group["arm"], group["regime"], group["frame"], "All", group["medians"]))
    lines.extend(["", "## Size of the intervention", "",
                  "Mass moved sums the two heads, with maximum 2. The two rightmost columns show mean Euclidean "
                  "change in the mixed value vector before output projection, summarized by the median seed.", "",
                  "| Model | Training | Query | Noun mass | Mass moved | Change A | Change B |",
                  "|---|---|---|---:|---:|---:|---:|"])
    for g in summary:
        s = g["medians"]
        lines.append(f"| {g['arm']} | {g['regime']} | {g['frame']} | {s['noun_mass']:.4f} | "
                     f"{s['mass_moved']:.4f} | {s['value_l2_a']:.3f} | {s['value_l2_b']:.3f} |")
    cases = [s for r in records for s in r["frames"].values()]
    lines.extend(["", f"Maximum per-head matching or noun-mass error was {max(s['max_displacement_error'] for s in cases):.3g}. "
                  f"Maximum clean replay error was {max(s['max_replay_error'] for s in cases):.3g} logits. "
                  f"Unmodified replay changed {sum(s['replay_argmax_changes'] for s in cases)} top predictions. "
                  "Original clean counts matched the training reports. Equal attention movement can change values "
                  "unequally. The intervention uses known noun positions and leaves open how the original selection arose.", "",
                  "## Every seed", "", *table()])
    for rec in records:
        for frame, scores in rec["frames"].items():
            lines.append(row(rec["arm"], rec["regime"], frame, rec["seed"], scores))
    lines.extend(["", "## Raw predictions", "",
                  "Each compressed JSON Lines file contains both frames with all predictions, positions and movement sizes. "
                  "The summary includes clean successes and failures separately, six-answer scene counts and byte hashes.", "",
                  "[Prospective plan](../../THREE_WAY.md) · [Code](../../three_way.py) · [Summary](results.json)", ""])
    lines.extend(f"- [{r['predictions']}]({r['predictions']})" for r in records)
    return "\n".join(lines) + "\n"


def run():
    initial = sources()
    models = unlock()
    prompts = data.heldout(3, mixed=True, split="test")
    require(all(len(prompts[f]) == 2700 for f in FRAMES), "Wrong evaluation size")
    records = []
    OUT.mkdir(parents=True, exist_ok=True)
    for (arm, regime, seed), (net, rec, metadata_hash) in models.items():
        path = OUT / f"{arm}_{regime}_{seed}.jsonl.gz"
        tmp = path.with_suffix(".part")
        frames = {}
        with tmp.open("wb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb",
                                                   mtime=0, compresslevel=4) as stream:
            for frame in FRAMES:
                result, info = evaluate(net, prompts[frame])
                old = rec["scores"]["3"][frame]
                require((result["correct"], result["complete"], result["prompts"], result["scenes"]) ==
                        (old["correct"], old["scenes"], old["prompts"], old["n_scenes"]),
                        f"Baseline mismatch in {path.name} {frame}")
                frames[frame] = result
                write_rows(stream, frame, prompts[frame], info)
        tmp.replace(path)
        records.append(dict(arm=arm, seed=seed, regime=regime, frames=frames, checkpoint_sha256=rec["sha256"],
                            metadata_sha256=metadata_hash, predictions=path.name, predictions_sha256=study.digest(path)))
        print(arm, regime, seed, "brief gap", round(frames["brief"]["contrast"], 5), flush=True)
    require(sources() == initial, "Sources changed during evaluation")
    summary = report(records)
    study.write_json(OUT/"results.json", dict(sources=initial, torch=str(torch.__version__),
                                            records=records, summary=summary))
    (OUT/"README.md").write_text(markdown(records, summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True,
                        help="Verify all 20 checkpoints, then run the held-out intervention.")
    parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    try:
        run()
    except ValueError as e:
        parser.exit(2, f"Stopped. {e}\n")


if __name__ == "__main__":
    main()
