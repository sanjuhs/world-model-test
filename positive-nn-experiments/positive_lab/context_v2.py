"""Validation-only matched-suffix comparisons across final language checkpoints."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from curriculum.loader import DATA, IGNORE
from . import context_check as cc, long_context as lc, tied_lm
from .progression import ProgressiveLM, RUNS

OUT = RUNS / "context_v2"
COHORTS = {
    "tied64": ("tied_B", "tied_signed"),
    "mixed64": ("C", "signed"),
    "growing64": ("signed", "B", "C", "A"),
    "mixed_tied64": ("tied_B",),
}
SEEDS = (101, 202, 303)
COMMAND = ("OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
           "VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B -m positive_lab.context_v2")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def parity(got, expected):
    """Compare all old quantities, including high-confidence losses, seed by seed."""
    if isinstance(expected, dict):
        require(got.keys() == expected.keys(), "Inconsistent cached fields")
        return max(parity(got[k], v) for k, v in expected.items())
    if isinstance(expected, float):
        err = abs(got - expected)
        require(err <= 1e-6, f"Cached value changed by {err}")
        return err
    require(got == expected, "Cached count mismatch")
    return 0.


def swaps(probe):
    """Where does each gold label go, and does its earlier prefix really differ?"""
    inverse = np.argsort(probe.perm)
    prefixes = [None] * len(inverse)
    for x, flat, ids in probe.batches:
        a = x.numpy().astype("<u2")
        for i, p in zip(ids, flat.tolist()):
            window, col = divmod(p, a.shape[1])
            prefixes[i] = a[window, :col+1].tobytes()
    changed = np.array([prefixes[i] != prefixes[j] for i, j in enumerate(inverse)])
    require(None not in prefixes and int((~changed).sum()) == probe.metadata["identical_prefix"],
            "Incorrect prefix assignment")
    return inverse, changed


def prepare():
    rows = list(cc.validation())
    totals = Counter()
    for _, _, mode, _, y in rows:
        totals[mode] += int(np.count_nonzero(y != IGNORE))
    original = read(lc.OUT / "summary.json")["probes"]
    train = np.fromfile(DATA / "train_1.bin", dtype="<u2")
    probes, coverage = {}, {}
    for k in lc.LENGTHS:
        p, suffixes = lc.suffix_probe(rows, k)
        control = lc.suffix_control(p, suffixes, train)
        key = str(k)
        require(control["gain"] == 0. and dict(p.metadata, control=control) == original[key],
                "Different validation matches or suffix-only control")
        inv, changed = swaps(p)
        probes[key] = p, inv, changed
        cover = dict(original[key], by_mode={})
        for mode, count in totals.items():
            mask = p.mode == mode
            cover["by_mode"][mode] = dict(total=count, matched=int(mask.sum()),
                identical_prefix=int((mask & ~changed).sum()),
                identical_label=int((mask & (p.gold == p.gold[inv])).sum()))
        coverage[key] = cover
    return probes, coverage


@torch.inference_mode()
def measure(net, p, inverse, changed):
    """Keep the archive's exact batches and arithmetic. Reindex the same scores for swaps."""
    net.eval()
    n = len(p.gold)
    actual, shuffled, margin = np.full((3, n), np.nan)
    prediction = np.full(n, -1)
    for x, flat, idx in p.batches:
        states = net.encode(x)[0][-1].flatten(0, 1).index_select(0, flat)
        scores = net.logits(states)
        values, ids = scores.topk(2, dim=-1)
        prediction[idx] = ids[:, 0].numpy()
        margin[idx] = (values[:, 0] - values[:, 1]).numpy()
        y = np.stack((p.gold[idx], p.gold[p.perm[idx]]), axis=1)
        nll = -scores.log_softmax(-1).gather(1, torch.from_numpy(y))
        actual[idx], shuffled[idx] = nll.numpy().T
    require(np.isfinite([actual, shuffled, margin]).all(), "Unscored target")
    flips = prediction != prediction[inverse]
    delta = np.abs(np.exp(-actual) - np.exp(-shuffled[inverse]))
    sensitivity = {}
    for mode in ["total", *np.unique(p.mode).tolist()]:
        mask = changed if mode == "total" else changed & (p.mode == mode)
        n = int(mask.sum())
        sensitivity[mode] = dict(n=n, flips=int(flips[mask].sum()),
            flip_rate=float(flips[mask].mean()) if n else None,
            mean_abs_probability_change=float(delta[mask].mean()) if n else None)
    return cc.metrics(p, actual, shuffled, prediction, margin), sensitivity


def self_test():
    torch.manual_seed(345)
    net = ProgressiveLM("B", 8, 2).eval()
    rows = []
    for a, y in [(13, 6), (14, 7), (15, 4), (15, 5)]:
        x = np.array([2, a, 16, 17, 18, 19, 20, 21, 22, 23])
        target = np.full(10, IGNORE)
        target[-1] = y
        rows.append(("story", 1, "lm", x, target))
    for k in lc.LENGTHS:
        probe, _ = lc.suffix_probe(rows, k)
        inv, changed = swaps(probe)
        new, extra = measure(net, probe, inv, changed)
        parity(new, cc.evaluate(net, probe))
        # Independent direct replacement at fixed labels, including a cycle longer than two.
        x = torch.stack([batch[j // batch.shape[1]] for batch, flat, _ in probe.batches
                         for j in flat.tolist()])
        idx = np.concatenate([ids for _, _, ids in probe.batches])
        with torch.no_grad():
            probs = net(x[torch.from_numpy(idx.argsort())])[:, -1].softmax(-1).numpy()
        gold = probe.gold
        moves = np.abs(probs[np.arange(len(gold)), gold] - probs[inv, gold])
        np.testing.assert_allclose(extra["lm"]["mean_abs_probability_change"],
                                   moves[changed].mean(), atol=1e-6)
        require(extra["total"]["flips"] == np.count_nonzero(
            (probs.argmax(1) != probs[inv].argmax(1)) & changed), "Wrong swaps")
    print("Synthetic 4/8 suffix parity and direct prefix swaps passed")


def score(group, kind, seed, probes, hashes, key, oldkey, verify):
    stem = f"{kind}_{seed}_s4"
    path = RUNS / group / (stem + ".pt")
    side = path.with_suffix(".json")
    if group == "mixed_tied64" and not (path.exists() and side.exists()):
        return None
    raw = path.read_bytes()
    ckhash = sha256(raw).hexdigest()
    meta = dict(kind=kind, seed=seed, width=64, depth=8, stage=4)
    record = read(side)
    require(all(record[k] == v for k, v in meta.items()), f"Wrong metadata {side}")
    if group != "mixed_tied64":
        expected = hashes[group, kind, seed]
        require(ckhash == expected["checkpoint_sha256"] and
                digest(side) == expected["stage_sha256"][side.name], f"Changed model {path}")
    identity = dict(**meta, group=group, checkpoint_sha256=ckhash, stage_sha256=digest(side),
                    probe_sha256=key)
    dest = OUT / f"{group}_{stem}.json"
    if dest.exists():
        row = read(dest)
        require(all(row[k] == v for k, v in identity.items()), f"Stale record {dest}")
    else:
        require(not verify, f"Missing record {dest}")
        ck = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
        require(all(ck[k] == v for k, v in meta.items()), f"Wrong checkpoint {path}")
        cls = tied_lm.TiedLM if kind.startswith("tied_") else ProgressiveLM
        net = cls(kind, 64, 8).eval()
        net.load_state_dict(ck["weights"], strict=True)
        require(torch.all(net.gain == 1), "Inactive layers")
        row = dict(identity, suffix={}, swaps={})
        for k, args in probes.items():
            row["suffix"][k], row["swaps"][k] = measure(net, *args)
    if group == "growing64":
        cached = read(lc.OUT / (stem + ".json"))
        require(cached["checkpoint_sha256"] == ckhash and cached["probe_sha256"] == oldkey,
                f"Different original inputs for {stem}")
        row["max_archive_error"] = parity(row["suffix"], cached["suffix"])
    if not dest.exists():
        cc.save(dest, row)
    return row


def render(summary):
    rows = summary["checkpoints"]
    lines = ["# Does the earlier prefix help when the last tokens match?", "",
        "All scores use frozen eight-layer models on the same four validation lessons. "
        "The earlier-prefix gain is shuffled minus actual next-token loss in nats per matched "
        "token. Positive values mean the original pairing predicts the next token better.", "",
        "## Coverage", "",
        "| Suffix | Scope | Matched / total | Coverage | Identical prefix | Same label |",
        "|---:|---|---:|---:|---:|---:|"]
    for k, cover in summary["probes"].items():
        for mode, r in [("All", cover), ("Prose", cover["by_mode"]["lm"]),
                        ("QA", cover["by_mode"]["qa"]), ("Writing", cover["by_mode"]["writing"])]:
            n = r["matched"]
            lines.append(f"| {k} | {mode} | {n:,} / {r['total']:,} | {n/r['total']:.2%} | "
                         f"{r['identical_prefix']/n:.2%} | {r['identical_label']/n:.2%} |")
    lines += ["", "Within source, lesson, response mode, window position and exact ordered suffix, "
        "we cycle next-token labels after shuffling each group with seed 84137. Singleton groups "
        "are excluded. All matches contribute to gain, including identical prefixes and labels. "
        "A predictor using only the matched suffix has zero gain at both lengths.", ""]
    def numbers(r):
        return [float((r["suffix"][k]["total"] if mode == "total" else
                      r["suffix"][k]["by_mode"][mode])["gain"])
                for mode in ("total", "lm", "qa") for k in ("4", "8")]
    for aggregate in (True, False):
        lines += ["## " + ("Mean gain across available seeds" if aggregate else "Gains by seed"), "",
            "| Schedule | Model | " + ("Runs" if aggregate else "Seed") +
            " | All 4 | All 8 | Prose 4 | Prose 8 | QA 4 | QA 8 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for group, kinds in COHORTS.items():
            for kind in kinds:
                cohort = [r for r in rows if (r["group"], r["kind"]) == (group, kind)]
                if not cohort:
                    continue
                for chunk in ([cohort] if aggregate else [[r] for r in cohort]):
                    index = len(chunk) if aggregate else chunk[0]["seed"]
                    vals = [mean(v) for v in zip(*(numbers(r) for r in chunk))]
                    lines.append(f"| {group} | {kind} | {index} | " +
                                 " | ".join(f"{v:+.6f}" for v in vals) + " |")
        lines.append("")
    lines += ["## Sensitivity to a different prefix", "",
        "For each target use the inverse cycle to find the replacement prefix with the same suffix. "
        "Exclude exact prefix duplicates here only. Report the fraction of top predictions that "
        "change and the mean absolute shift in probability of the original gold token on prose. "
        "This measures sensitivity regardless of whether it helps. Both use the same saved forward "
        "scores as the gain calculation.", "",
        "| Schedule | Model | All flip 4 | All flip 8 | Prose flip 4 | Prose flip 8 | Prose Δp 4 | Prose Δp 8 |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for group, kinds in COHORTS.items():
        for kind in kinds:
            cohort = [r for r in rows if (r["group"], r["kind"]) == (group, kind)]
            if cohort:
                vals = [mean(r["swaps"][k][mode][metric] for r in cohort)
                        for mode, metric in [("total", "flip_rate"), ("lm", "flip_rate"),
                                             ("lm", "mean_abs_probability_change")] for k in ("4", "8")]
                lines.append(f"| {group} | {kind} | " + " | ".join(f"{v:.3%}" for v in vals) + " |")
    err = max(r["max_archive_error"] for r in rows if r["group"] == "growing64")
    lines += ["", "## Interpretation and verification", "",
        "The 4-token and 8-token columns cover different subsets. Repeated phrases, QA prompts, "
        "punctuation and templates dominate the matches. QA includes the question. Even a token "
        "immediately before the suffix can explain a gain. This fixed permutation of correlated "
        "tokens cannot establish general reasoning, reliable long-range recall or story quality. "
        "Logit confidence can change the magnitude of gain.", "",
        f"All 12 growing64 checkpoints reproduced the [original analysis](../long_context/README.md) "
        f"with a maximum absolute discrepancy of {err:.3g}. The original label counts and controls "
        "also matched. Previous checkpoint hashes match the recorded final exam. Newly available "
        "mixed_tied64 checkpoints use their own stage metadata and hashes. Incomplete seed sets are "
        "provisional. No test tokens were scored.", "",
        "[Detailed results](summary.json) · [Scorer](../../context_v2.py)", "",
        "To include completed checkpoints, run from the project root.", "", "    " + COMMAND,
        "", "Append `--verify` to check saved results without model inference.", ""]
    return "\n".join(lines)


def run(verify):
    oldkey = sha256(cc.fingerprint().encode() + Path(lc.__file__).read_bytes()).hexdigest()
    key = sha256((oldkey + digest(Path(__file__)) + digest(Path(tied_lm.__file__)) +
                  digest(DATA / "train_1.bin") + str(torch.__version__)).encode()).hexdigest()
    hashes = {(r["group"], r["model"], r.get("seed")): r for r in
              read(RUNS / "final_exam/results.json")["results"]}
    probes, coverage = prepare()
    rows = []
    for group, kinds in COHORTS.items():
        for kind in kinds:
            for seed in SEEDS:
                r = score(group, kind, seed, probes, hashes, key, oldkey, verify)
                if r is not None:
                    rows.append(r)
                    print(group, kind, seed, [round(v["total"]["gain"], 6)
                          for v in r["suffix"].values()], flush=True)
    summary = dict(probe_sha256=key, archive_probe_sha256=oldkey, probes=coverage, checkpoints=rows)
    report = render(summary)
    if not verify:
        cc.save(OUT / "summary.json", summary)
        (OUT / "README.md").write_text(report)
    require(read(OUT / "summary.json") == summary and (OUT / "README.md").read_text() == report,
            "Saved report differs")
    print(f"Verified {len(rows)} checkpoints")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    flags = cli.add_mutually_exclusive_group()
    flags.add_argument("--self-test", action="store_true")
    flags.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.self_test:
        self_test()
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.verify)
