"""Retest two tied architectures on the original fixed 14-token retrieval task.

This exploratory rerun keeps run.fit intact, including sampler seed and optimizer.
From the project root run .venv/bin/python -B -m positive_lab.tied_primary.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import torch

from curriculum import binding
from . import distance, run, stress, tying

OUT = run.DEFAULT / "tied_primary"
ORIGINAL = ("signed", "B", "C")
NEW = ("tied_B", "tied_signed")
ARMS = ORIGINAL + NEW
SEEDS = stress.SEEDS
SCHEDULE = dict(width=48, depth=2, steps=600, batch=64, lr=.007, test=True, aux=False)


def data_for_training(raw):
    data = {s: run.tensors(raw[s]) for s in ("train", "val", "test")}
    data["vocab"] = raw["vocab"]
    assert data["train"][0].shape == (20000, 14)
    assert data["val"][0].shape == data["test"][0].shape == (2000, 14)
    return data


def model_factory(arm, vocab, *, dim, layers):
    assert arm in NEW and (vocab, dim, layers) == (50, 48, 2)
    net = tying.build(arm, dim)
    assert sum(p.numel() for p in net.parameters()) == 41720
    return net


def train(data):
    settings = SimpleNamespace(**SCHEDULE, threads=1, tag=OUT.name)
    signature = {p.name: stress.digest(p) for p in
                 (run.BASE / "run.py", run.BASE / "network.py", Path(binding.__file__),
                  Path(tying.__file__))}
    funcs = (data_for_training, model_factory, train)
    signature["train_driver"] = hashlib.sha256("".join(map(inspect.getsource, funcs)).encode()).hexdigest()
    for seed in SEEDS:
        for arm in NEW:
            pt = OUT / f"{arm}_{seed}.pt"
            dest = pt.with_suffix(".json")
            if dest.exists() and pt.exists():
                previous = json.loads(dest.read_text())
                if (previous.get("training_sha256") == signature and previous.get("config") == vars(settings)
                        and previous.get("checkpoint_sha256") == stress.digest(pt)):
                    continue
                raise RuntimeError(f"Training provenance changed for {pt}. Preserve existing runs separately.")
            # The sole model swap is local to the original constructor lookup.
            with patch.object(run, "Tiny", model_factory):
                run.fit(settings, data, arm, seed)
            rec = json.loads(dest.read_text())
            rec.update(training_sha256=signature, checkpoint_sha256=stress.digest(pt))
            tmp = dest.with_suffix(".part")
            tmp.write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")
            tmp.replace(dest)


class ForwardAudit(torch.overrides.TorchFunctionMode):
    """Check floating tensor outputs of PyTorch operations in the model's forward pass."""

    def __init__(self):
        self.ops = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        value = func(*args, **(kwargs or {}))
        if torch.is_tensor(value) and value.is_floating_point():
            lo, hi = torch.aminmax(value)
            if not (0 <= float(lo) <= float(hi) < float("inf")):
                raise ArithmeticError(f"Unexpected range in {func.__name__}")
            rec = self.ops.setdefault(func.__name__, dict(calls=0, low=float(lo), high=float(hi)))
            rec.update(calls=rec["calls"] + 1, low=min(rec["low"], float(lo)),
                       high=max(rec["high"], float(hi)))
        return value


@torch.inference_mode()
def verify_nonnegative(net, ids):
    if net.kind != "B" or not all(b.kind == "B" and b.positive and b.cp for b in net.layers):
        raise ValueError("Expected tied B")
    if any(b.calibrated.item() or b.threshold.count_nonzero() for b in net.layers):
        raise ValueError("Unexpected threshold calibration")
    low = min(float(p.min()) for p in net.parameters())
    if low < 0 or not all(p.isfinite().all() for p in net.parameters()):
        raise ArithmeticError("Invalid parameters")
    check = ForwardAudit()
    for x in ids.split(128):
        with check:
            net(x)
    if not {"exp", "matmul", "div", "square", "sqrt"} <= check.ops.keys():
        raise ValueError("Missing forward operators")
    return dict(parameter_minimum=low, prompts=len(ids), floating_operations=check.ops)


def load(arm, seed):
    folder = OUT if arm in NEW else stress.PRIMARY
    stem = folder / f"{arm}_{seed}"
    path = stem.with_suffix(".pt")
    rec = json.loads(stem.with_suffix(".json").read_text())
    for key, expected in SCHEDULE.items():
        assert rec["config"][key] == expected
    assert rec["training_examples_seen"] == 38400 and rec["params"] == 41720
    assert rec["kind"] == arm and rec["seed"] == seed
    for p in (run.BASE / "network.py", run.BASE / "run.py", Path(binding.__file__)):
        assert rec["source_sha256"][p.name] == stress.digest(p)
    raw = torch.load(path, map_location="cpu", weights_only=True)
    assert raw["kind"] == arm and raw["vocab"] == binding.VOCAB
    assert raw["dim"] == 48 and raw["layers"] == 2
    net = tying.build(arm).eval()
    net.load_state_dict(raw["state_dict"], strict=True)
    return net, rec, stress.digest(path)


def strong(score):
    # Convert saved float32 proportions to integer counts for exact boundary checks.
    return round(score["pair"] * 1000) >= 900 and round(score["accuracy"] * 2000) >= 1900


@torch.inference_mode()
def assess(arm, seed, test, groups):
    net, rec, sha = load(arm, seed)
    masks = [torch.zeros(b.up.shape[1]) for b in net.layers]
    paired = {}
    for case, options in (("test", {}), ("test_no_attention", {"no_attention": True}),
                          ("test_no_mlp", {"masks": masks})):
        score = run.evaluate(net, test, **options)[-1]
        expected = rec["scores"][case][-1]
        for metric in ("accuracy", "pair", "forced", "forced_pair"):
            assert score[metric] == expected[metric], (arm, seed, metric)
        paired[case] = score
    frames = distance.evaluate(net, groups)
    restored = stress.metrics(stress.predict(net, groups["short"], restore_gap=True), groups)
    item = dict(arm=arm, seed=seed, checkpoint_sha256=sha, strong=strong(paired["test"]),
                paired=paired, frames=frames, short_restored_distance=restored)
    if arm == "tied_B":
        item["nonnegative_audit"] = verify_nonnegative(net, test[0])
    return item


def summarize(results):
    summary = {}
    for arm in ARMS:
        rows = [r for r in results if r["arm"] == arm]
        assert [r["seed"] for r in rows] == list(SEEDS)

        def metric(*keys):
            values = []
            for row in rows:
                value = row
                for k in keys:
                    value = value[k]
                values.append(value)
            return dict(min=min(values), median=median(values), max=max(values))

        summary[arm] = dict(strong_runs=sum(r["strong"] for r in rows),
                            accuracy=metric("paired", "test", "accuracy"),
                            pair=metric("paired", "test", "pair"),
                            no_attention=metric("paired", "test_no_attention", "pair"),
                            no_mlp=metric("paired", "test_no_mlp", "pair"),
                            all_four={frame: metric("frames", frame, "all_four") for frame in distance.FRAMES},
                            restored=metric("short_restored_distance", "all_four"))
    return summary


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    raw = binding.make_data()
    data = data_for_training(raw)
    train(data)
    groups = stress.make_groups(raw["test"])
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            record = assess(arm, seed, data["test"], groups)
            rows.append(record)
            print(arm, seed, "pair", round(record["paired"]["test"]["pair"], 4),
                  "four", round(record["frames"]["original"]["all_four"], 4), flush=True)
    sources = [Path(__file__), Path(binding.__file__), run.BASE / "network.py",
               Path(run.__file__), Path(tying.__file__), Path(stress.__file__), Path(distance.__file__)]
    report = dict(exploratory=True, seeds=SEEDS, schedule=SCHEDULE, torch=str(torch.__version__),
                  train_prompts=20000, test_prompts=2000, test_pairs=1000,
                  test_stories=len(groups["target"]) // 4, parameters=41720,
                  frames={k: (q + " NAME").strip() for k, q in distance.FRAMES.items()},
                  summary=summarize(rows), records=rows,
                  sources={p.name: stress.digest(p) for p in sources})
    (OUT / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (OUT / "README.md").write_text(markdown(report))


def markdown(report):
    summary = report["summary"]
    tb = summary["tied_B"]
    lines = ["# Can a fully nonnegative model retrieve the right item?", "",
             f"**Tied B passed {tb['strong_runs']}/5 runs** on the original fixed-length task. "
             f"Its median paired score was {tb['pair']['median']:.1%}. "
             f"The original B passed {summary['B']['strong_runs']}/5. "
             "This exploratory experiment reuses the original noun split and seeds. "
             "It is separate from the [new split and varied layouts](../../TYING.md).", "",
             "## Paired retrieval", "",
             "Each of 1,000 test pairs swaps two owners, holds both items and the question fixed, and requires both answers to be correct. "
             "All predictions use the full 50-word vocabulary. A strong seed scores at least 90% on pairs and 95% on the 2,000 individual prompts. "
             "The [original decision rule](../../PROTOCOL.md) requires four strong seeds out of five for repeatability. "
             "The table gives medians across all seeds and a range for the paired score.", "",
             "| Model | Strong | Accuracy | Paired | Paired range | No attention, paired | No MLP, paired |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, row in summary.items():
        p = row["pair"]
        lines.append(f"| {arm} | {row['strong_runs']}/5 | {row['accuracy']['median']:.2%} | "
                     f"{p['median']:.2%} | {p['min']:.2%}–{p['max']:.2%} | "
                     f"{row['no_attention']['median']:.2%} | {row['no_mlp']['median']:.2%} |")
    lines.extend(["", "Removing every attention update takes tied B to zero paired accuracy. "
                  f"Silencing all feedforward units after training leaves {tb['no_mlp']['min']:.1%}–{tb['no_mlp']['max']:.1%} paired. "
                  "Attention is necessary for this result. The feedforward competition could still have helped optimization. "
                  "Its contribution during training would take a separate retraining study.", "",
                  "## Change the question", "",
                  f"Each of {report['test_stories']:,} distinct test stories must pass both owner questions in both clause orders. "
                  "These four-way scores use one vote per story, so they have a different denominator from the paired scores. "
                  "The table gives five-seed medians. Training always used 14 tokens and the question “Item kept by NAME”. "
                  "The last column removes “kept” but preserves the original relative distances as a diagnostic.", "",
                  "| Model | 14 original | 14 the Item by | 13 kept by | 13 Item by | 12 by | 11 name only | 13 Item by, restored distances |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    order = ("original", "new_14", "alt_train", "short", "new_12", "name_only")
    for arm, row in summary.items():
        values = [row["all_four"][f]["median"] for f in order] + [row["restored"]["median"]]
        lines.append("| " + arm + " | " + " | ".join(f"{v:.2%}" for v in values) + " |")
    lines.extend(["", f"Tied B scored {tb['all_four']['original']['median']:.2%} on the original four-way test, "
                  f"{tb['all_four']['short']['median']:.2%} after deleting “kept”, and {tb['restored']['median']:.2%} "
                  "when we restored the original relative distances. This control tests sensitivity to spacing. "
                  "It cannot establish transfer to arbitrary prompts.", "",
                  "## Every seed", "",
                  "The two ablations report paired accuracy. The last four columns report four-way success with one question form at each length.", "",
                  "| Model | Seed | Individual | Paired | No attention | No MLP | 14 original | 13 Item by | 12 by | 11 name only |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for arm in ARMS:
        for study in report["records"]:
            if study["arm"] != arm:
                continue
            p, f = study["paired"], study["frames"]
            values = [p["test"]["accuracy"], p["test"]["pair"], p["test_no_attention"]["pair"],
                      p["test_no_mlp"]["pair"]] + [f[k]["all_four"] for k in ("original", "short", "new_12", "name_only")]
            lines.append(f"| {arm} | {study['seed']} | " + " | ".join(f"{v:.2%}" for v in values) + " |")
    lines.extend(["", "## What changed", "",
                  "Tied B starts from C’s initialization. Each block shares query and key weights, applies a nonnegative Gram transform to combined values, "
                  "and uses a feedforward matrix and its transpose. Tied B replaces C’s signed threshold subtraction with B’s squared activation divided "
                  "by 0.5 plus the sum of squares in each group of eight. Tied signed uses the same ties with signed factors and ordinary ReLU.", "",
                  "The tied models allocate 240 feedforward units per layer. Untied B has 96. Every model has 41,720 parameters. "
                  "Tying, parameter allocation and initialization change together in the comparison to B. Tied signed also succeeds, so "
                  "the data support the feasibility of nonnegative inference while leaving its specific benefit unresolved.", "",
                  "For tied B, all learned weights are projected to be nonnegative. Scores, states, divisors and outputs are nonnegative. "
                  "Masked attention entries can be zero. The script checks finite parameter values and monitors floating tensor outputs of "
                  "PyTorch operations during all 2,000 ordinary test prompts per tied B checkpoint. "
                  "The JSON includes observed ranges by operation. Losses, gradients and optimizer updates use signed arithmetic. "
                  "The nonnegative claim concerns the model’s forward computation.", "",
                  "## Reproduce", "",
                  "We reused signed, B and C from [the primary checkpoints](../primary48). "
                  "The two new arms use [the original trainer](../../run.py) with [the tied constructors](../../tying.py). "
                  "Each seed draws the same 64 training indices per step with replacement from 20,000 prompts for 600 AdamW steps at 0.007. "
                  "Models have two layers, two heads, width 48 and only a final answer loss. All results use the last checkpoint. "
                  "The original C retains its original training calibration. Evaluation freezes every model.", "",
                  "From the project root run the following command. Unchanged tied checkpoints are reused.", "",
                  "```sh", "OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B -m positive_lab.tied_primary",
                  "```", "", "[Raw metrics and hashes](results.json) · [Driver](../../tied_primary.py)", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    main()
