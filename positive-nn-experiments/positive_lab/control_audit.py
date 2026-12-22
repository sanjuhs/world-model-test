"""Read-only verification of saved next-token evaluations and matched controls.

Only --write creates files, exclusively under runs/control_audit. No model
inference, prompt decoding or optimizer steps take place here.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

LAB = Path(__file__).resolve().parent
RUNS = LAB / "runs"
OUT = RUNS / "control_audit"
DATA = LAB.parent / "corpus_v1" / "data"
SEEDS = (101, 202, 303)
MODELS = ("signed", "B", "C")
BASE = "growing64"
COND = {BASE: "Growing with early predictions", "last64": "Final prediction only",
        "fixed64": "Eight layers throughout", "mixed64": "Shuffled lessons"}
GROUPS = {**dict.fromkeys(COND, MODELS), BASE: ("signed", "A", "B", "C"),
          "tied64": ("tied_B", "tied_signed")}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isclose(a, b, rel_tol=1.e-8, abs_tol=1.e-7)


def verify_inputs(exam):
    hashes = exam["inputs"]
    roots = {"loader.py": LAB.parent / "curriculum", "manifest.json": DATA}
    manifest = read(DATA / "manifest.json")
    for name, value in hashes["data_sha256"].items():
        check(sha(DATA / name) == value, name)
        if name != "manifest.json":
            check(manifest["sha256"][name] == value, name)
    schedule = read(RUNS / "mixed64/schedule.json")
    for group in (hashes["source_sha256"], schedule["files"], read(RUNS / "tied64/sources.json")):
        for name, expected in group.items():
            check(sha(roots.get(name, LAB) / name) == expected, name)
    counts = [manifest["parts"][f"train_{s}"]["tokens"] for s in range(1, 5)]
    matrix = schedule["source_stage_tokens_by_phase"]
    check([sum(row) for row in matrix] == counts == [sum(c) for c in zip(*matrix)],
          "Mixed order changed lesson token totals")
    check(sum(counts) == exam["train_tokens"] == 10001748 and sum(schedule["steps"]) == 8102,
          "Changed training targets or steps")
    return manifest, schedule


def verify_scores(rec, manifest):
    """Reconstitute every aggregate using the four stage totals."""
    check(set(rec["stages"]) == {"1", "2", "3", "4"}, "Lesson coverage")
    for group in ("all", "prose", "exercises"):
        cells = [stage[group] for stage in rec["stages"].values()]
        aggregate = rec["aggregate"][group]
        for field in ("tokens", "correct", "nll"):
            check(close(aggregate[field], sum(x[field] for x in cells)), "Invalid aggregate " + field)
    for stage, scores in [*rec["stages"].items(), ("all", rec["aggregate"])]:
        expected = (manifest["totals"]["test"] if stage == "all" else
                    manifest["parts"]["test_" + stage])["tokens"]
        check(scores["all"]["tokens"] == expected, "Test token count")
        for field in ("tokens", "correct", "nll"):
            check(close(scores["all"][field], scores["prose"][field] + scores["exercises"][field]),
                  "Inconsistent source split")
        for name in ("all", "prose", "exercises"):
            cell = scores[name]
            check(0 <= cell["correct"] <= cell["tokens"] and cell["nll"] >= 0
                  and close(cell["accuracy"], cell["correct"] / cell["tokens"])
                  and close(cell["ce"], cell["nll"] / cell["tokens"])
                  and close(cell["ppl"], math.exp(cell["ce"])), "Metric identity")


def verify_model(rec, manifest, schedule):
    tag, kind, seed = rec["group"], rec["model"], rec["seed"]
    folder = RUNS / tag
    val = []
    seconds = 0.
    for s in range(1, 5):
        stem = f"{kind}_{seed}_s{s}"
        path = folder / (stem + ".json")
        check(sha(path) == rec["stage_sha256"][path.name], path.name)
        check(path.with_suffix(".pt").is_file(), "Missing checkpoint " + stem)
        meta = read(path)
        opt = meta["settings"]
        fixed = 8 if tag == "fixed64" else 0
        check((meta["seed"], meta["kind"], meta["stage"], meta["depth"], meta["width"])
              == (seed, kind, s, fixed or 2 * s, 64), stem + " identity")
        check((opt["tag"], opt["final_only"], opt["fixed_depth"], opt["batch"], opt["limit"], opt["lr"])
              == (tag, tag == "last64", fixed, 24, None, .003), stem + " settings")
        check(meta["targets"] == meta["history"][-1]["tokens"] == manifest["parts"][f"train_{s}"]["tokens"]
              and meta["validation"]["targets"] == manifest["parts"][f"val_{s}"]["tokens"]
              and meta["steps"] == meta["history"][-1]["step"] == schedule["steps"][s - 1], stem + " budget")
        check(all(schedule["files"][name] == h for name, h in meta["sha256"].items()), stem + " provenance")
        val.append(meta["validation"]["layers"][-1]["ce"])
        seconds += meta["elapsed"]
    check(sha(path.with_suffix(".pt")) == rec["checkpoint_sha256"], stem + " final weights")
    check(rec["parameters"] == 788481 and rec["depth"] == 8, stem + " final size")
    return dict(val4=val[-1], seconds=seconds, test_ppl=rec["aggregate"]["all"]["ppl"],
                test_ce=rec["aggregate"]["all"]["ce"],
                stages=[rec["stages"][str(i)]["all"]["ce"] for i in range(1, 5)])


def compare(ref, alt):
    """Inputs are three matched seeds in the same order. Negative favors alt."""
    check(len(ref) == len(alt) == 3, "Need three matched seeds")
    diff = {key: [a[key] - b[key] for a,b in zip(alt,ref)] for key in ("val4", "test_ce")}
    diff["stage_ce"] = [mean(a["stages"][i] - b["stages"][i] for a,b in zip(alt,ref))
                        for i in range(4)]
    return diff


def summarize():
    path = RUNS / "final_exam/results.json"
    exam = read(path)
    manifest, schedule = verify_inputs(exam)
    records = {}
    baselines = []
    for row in exam["results"]:
        verify_scores(row, manifest)
        if row["group"] == "baseline":
            baselines.append(row["model"])
            continue
        key = (row["group"], row["model"], row["seed"])
        check(key not in records, "Duplicate seed")
        records[key] = verify_model(row, manifest, schedule)
    expected = {(g,k,s) for g,arms in GROUPS.items() for k in arms for s in SEEDS}
    check(records.keys() == expected and sorted(baselines) == ["previous-token", "unigram"],
          "Incomplete comparison")
    pairs = {}
    for model in MODELS:
        ref = [records[BASE,model,s] for s in SEEDS]
        pairs[model] = {}
        for tag in COND:
            alt = [records[tag,model,s] for s in SEEDS]
            pairs[model][tag] = dict(mean_ppl=mean(x["test_ppl"] for x in alt),
                mean_minutes=mean(x["seconds"] for x in alt)/60, **compare(ref,alt))
    return dict(final_exam_sha256=sha(path), schedule_sha256=sha(RUNS / "mixed64/schedule.json"),
                runs=len(records), stages=len(records)*4, train_tokens=exam["train_tokens"],
                test_tokens=manifest["totals"]["test"]["tokens"], pairs=pairs,
                summed_seconds=sum(x["seconds"] for x in records.values()))


def markdown(obj):
    lines = ["# Which training choices helped?", "",
        "The answer depends on the architecture and which lessons we score. All comparisons use the same 10,001,748 training targets and 8,102 updates per run. They compare completed eight-layer checkpoints at seeds 101, 202 and 303. Each row changes one training choice. Fixed depth uses more compute.", "",
        "## Last lesson versus all four", "",
        "The planned measure was the change in fourth-lesson validation cross-entropy. The pooled test comparison was secondary. The two measures cover different text. Each difference is alternative minus original in nats per token. Negative values favor the alternative. The seed count gives the number of improvements out of three. PPL is mean per-seed perplexity on all 257,515 test targets. Minutes sum training-stage elapsed times per run and average across seeds. Concurrent jobs affect timings.", "",
        "| Model | Condition | Validation 4 Δ | Seeds | All-test Δ | Seeds | Test PPL | Minutes |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for kind, group in obj["pairs"].items():
        for tag, row in group.items():
            cells = [kind, COND[tag]]
            for field in ("val4", "test_ce"):
                xs = row[field]
                cells += [f"{mean(xs):+.3f}", f"{sum(x<0 for x in xs)}/3"] if tag != BASE else ["—","—"]
            cells += [f"{row['mean_ppl']:.2f}", f"{row['mean_minutes']:.1f}"]
            lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## What changed when we shuffled the lessons?", "",
        "The shuffled and staged models start with the same weights within each seed. Mixing rearranges intact minibatches and preserves the number of targets and updates in every phase. Each column below scores the same text in the same final checkpoint comparison. The values are mean changes in test cross-entropy by lesson.", "",
        "| Model | Lesson 1 | Lesson 2 | Lesson 3 | Lesson 4 |",
        "|---|---:|---:|---:|---:|"]
    for kind, group in obj["pairs"].items():
        lines.append("| " + " | ".join([kind] + [f"{x:+.3f}" for x in group["mixed64"]["stage_ce"]]) + " |")
    lines += ["", "Each test lesson contributes about a quarter of the pooled targets. The last training lesson accounts for about 40% of training targets. A result on the last lesson alone can therefore give a different recommendation from the full test. These are comparisons on one small curriculum. The experiment cannot separate when content was last seen from the effects of difficulty or lesson order.", "",
        "## Checks", "",
        f"Verified {obj['runs']} final checkpoint hashes against the saved evaluation, {obj['stages']} stage metadata hashes, the presence of each intermediate checkpoint, the evaluation inputs and the training schedule. Recomputed token totals, cross-entropy, perplexity and accuracy from saved sums for every model and both baselines. No text was decoded or scored again.", "",
        "[Protocol](../../CONTROLS.md) · [Paired numbers](summary.json) · [Individual tests](../final_exam/README.md) · [Verifier](../../control_audit.py)", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write this audit's two reports")
    args = parser.parse_args()
    data = summarize()
    files = {"summary.json": json.dumps(data, indent=2, allow_nan=False) + "\n",
             "README.md": markdown(data)}
    if args.write:
        OUT.mkdir(exist_ok=True)
        for name, text in files.items():
            (OUT/name).write_text(text)
    else:
        for name, text in files.items():
            check((OUT/name).read_text() == text, name + " differs from saved inputs")
    print("Verified 45 final checkpoints and 180 stages, including 27 controls.")


if __name__ == "__main__":
    main()
