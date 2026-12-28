"""Audit the archived Track 11 summaries offline with NumPy. No model execution."""
import hashlib
import json
from pathlib import Path
import random

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "positive_lab" / "runs" / "track11"
DENSE = "t11_swiglu_50m_s101"
V22 = "t11_cleanrail2_sbipolar_boltz_50m_v22_s101"
V24 = "t11_cleanrail2_sbipolar_boltz_50m_v24c_s101"
LABELS = {
    DENSE: "SwiGLU",
    "t11_semi_swiglu_50m_s101": "Semi-SwiGLU",
    "t11_topk_50m_s101": "TopK",
    V24: "CleanRail v2.4c",
    V22: "CleanRail v2.2",
    "t11_cleanrail2_hybrid_cswiglu_50m_v23_s101": "CleanRail v2.3",
}
SLICES = ("general_edu", "domain_medicine", "domain_aerospace", "domain_astrophysics")
# Lengths of the reconstructed review inputs in that order, measured in tokens.
LENGTHS = {"train": (119410, 242690, 380203), "val": (1100020, 460929, 51066, 25862)}
# Pin the original numeric records, including observations that have no saved
# per-window breakdown (e.g. random controls). Formatting changes are harmless.
DIGESTS = {
    "weights": "38db4ce7651e36495fdb5236f2675c62c09d9dde00977ab91347ac320d298e0c",
    "checkpoint_checks": "49f2e6eb7120bd50d37de20ccefde7314644669ddb9efd8c094a50bacf9e6b9f",
    "gating_results": "e54dd9691e24b6344d8d6819f6ead6b35cbc5481374246859394b5bc719382bc",
    "paired_results": "ab01ef99e24708eef5e956319eeec632933f66b4d839355c101c5271713589b3",
}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def numbers(values, count, label):
    a = np.asarray(values, dtype=np.float64)
    require(a.shape == (count,) and np.isfinite(a).all(), label)
    return a


def compare(saved, computed, label):
    require(np.shape(saved) == np.shape(computed) and
            np.allclose(saved, computed, atol=1e-10, rtol=1e-10), label)


def offsets(size, count, seed):
    return sorted(random.Random(seed).sample(range(0, size - 512, 512), count))


def check_inputs(paired, gating):
    manifest = json.loads((RUNS / "real_corpus_med250_manifest.json").read_bytes())
    shard = manifest["shards"]["val_general_edu"]
    require(paired["split"] == "val_general_edu" and paired["sha256"] == shard["sha256"]
            and shard["tokens"] == LENGTHS["val"][0], "general education shard")
    require((paired["windows"], paired["context"], paired["targets"], paired["seed"]) ==
            (128, 512, 65536, 31415), "paired sample size or seed")
    require(paired["starts"] == offsets(shard["tokens"], 128, 31415), "paired offsets")
    require(gating["split"] == "val" and gating["dose"] == 512, "ablation split or dose")
    require(len(gating["inputs"]) == 7, "input inventory")
    for split, sizes in LENGTHS.items():
        for i, size in enumerate(sizes):
            name = f"{split}_{SLICES[i]}.bin"
            spec = gating["inputs"][name]
            count = 64 if split == "train" else 24
            require(spec["offsets"] == offsets(size, count, 20261227 + i), f"{name} offsets")
    require(gating["inputs"]["val_general_edu.bin"]["sha256"] == shard["sha256"], "gating shard")
    digest = hashlib.sha256((HERE / "tokenizer_32k.json").read_bytes()).hexdigest()
    require(digest == "2a58281b36a296fc40d55062cedf9ec2a973e4f4c1b3e5e4c82cfbe198e84ced", "tokenizer")


def check_checkpoint(name, row):
    meta = json.loads((RUNS / f"{name}.json").read_bytes())["meta"]
    require(meta["run_name"] == name and meta["seed"] == 101 and meta["tokens_seen"] == 147456000,
            f"{name} training metadata")
    require(row["parameters"] == meta["parameters"] and row["strict"] == meta["strict"],
            f"{name} architecture")
    require(row["gradient_tensors"] > 0 and 0 < row["train_window_ce"] < np.inf
            and 0 <= row["prefix_max_abs_change"] < 1e-4, f"{name} checkpoint diagnostics")
    if row["strict"]:
        require(row["gates"] == meta["d_rail"] * meta["layers"] and
                row["maximum"] == (meta.get("cr_cfg") or {}).get("gate_max", 2.5),
                f"{name} gate configuration")
        require(0 <= row["at_max"] <= row["within_point_zero_one"] <=
                row["within_one_percent"] <= row["gates"], f"{name} gate counts")
    return meta


def verify():
    docs = {name: json.loads((HERE / f"{name}.json").read_bytes()) for name in DIGESTS}
    paired, gating = docs["paired_results"], docs["gating_results"]
    models, checks = paired["models"], docs["checkpoint_checks"]
    require(models.keys() == checks.keys() == docs["weights"].keys() == LABELS.keys(), "model inventory")
    require(set(gating["models"]) == set(list(LABELS)[:4]), "ablation model inventory")
    check_inputs(paired, gating)

    lines = ["General education, 128 paired windows. Change versus SwiGLU with 95% window intervals."]
    losses = {n: numbers(m["nll_by_window"], 128, n) for n, m in models.items()}
    draws = np.random.default_rng(31415).integers(128, size=(10000, 128))
    meta = {}
    for name, label in LABELS.items():
        meta[name] = check_checkpoint(name, checks[name])
        loss = losses[name]
        require((loss >= 0).all(), f"{name} negative loss")
        ppl = np.exp(loss.mean())
        compare(models[name]["ppl"], ppl, f"{name} perplexity")
        for baseline in (DENSE, V22):
            # Pair windows before averaging. Never bootstrap models independently.
            diff = loss - losses[baseline]
            change = 100 * np.expm1(diff.mean())
            interval = np.percentile(100 * np.expm1(diff[draws].mean(axis=1)), [2.5, 97.5])
            saved = models[name]["vs_" + baseline]
            compare(saved["percent"], change, f"{name} change vs {baseline}")
            compare(saved["interval95"], interval, f"{name} interval vs {baseline}")
            if baseline == DENSE:
                lines.append(f"{label:16} PPL {ppl:.3f}   {change:+.2f}% [{interval[0]:+.2f}, {interval[1]:+.2f}]")

    lines.append("512 units removed. Each column shows target loss change, random mean, control mean and ratio.")
    lines.append(f"{'Model':16} {'Medicine':32} Aerospace")
    for name, model in gating["models"].items():
        text = f"{LABELS[name]:16}"
        require(model["baseline_ppl"].keys() == set(SLICES), f"{name} baseline slices")
        for target in SLICES[1:3]:
            row = model[target]
            key = f"{name} {target}"
            units = np.asarray(row["masked_layer_unit"])
            require(units.shape == (512, 2) and units.dtype.kind in "iu" and
                    len(np.unique(units, axis=0)) == 512 and (units >= 0).all() and
                    (units < [meta[name]["layers"], meta[name]["d_ff"]]).all(), f"{key} units")
            require(row["delta_by_window"].keys() == row["mean_delta"].keys() == set(SLICES), key)
            means = {}
            for s in SLICES:
                means[s] = numbers(row["delta_by_window"][s], 24, key).mean()
                compare(row["mean_delta"][s], means[s], f"{key} mean for {s}")
            control = np.mean([v for s, v in means.items() if s != target])
            effect = means[target]
            ratio = effect / max(0.01, abs(control))
            compare(row["collateral"], control, f"{key} collateral")
            compare(row["ratio"], ratio, f"{key} ratio")
            random_mean = numbers(row["random_target"], 3, key).mean()
            require(effect > random_mean, f"{key} targeted change did not exceed random mean")
            text += f" {effect:.4f}  {random_mean:.4f}  {control:.4f}  {ratio:.2f}x  "
        lines.append(text.rstrip())

    for name, digest in DIGESTS.items():
        raw = json.dumps(docs[name], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        require(hashlib.sha256(raw).hexdigest() == digest, f"archived {name}.json changed")
    cap = checks[V24]
    lines.append(f"CleanRail v2.4c had {cap['at_max']}/{cap['gates']} MLP gates at {cap['maximum']}.")
    lines.append("Verified saved records and arithmetic only. No weights or corpus files were loaded.")
    return lines


if __name__ == "__main__":
    try:
        print(*verify(), sep="\n")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        raise SystemExit(f"Review verification failed for {error}") from error
