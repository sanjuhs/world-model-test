"""Frozen category probe. Only training-token histograms and synthetic frames."""
import argparse
import fcntl
import io
import hashlib
import json
from statistics import mean

import numpy as np
import torch
from tokenizers import Tokenizer

from . import progression as p
from .network import rms
from curriculum.loader import BOS

OUT = p.RUNS / "noun_probe"
PLAN = p.ROOT / "NOUN_PROBE.md"
ARMS = ("signed", "A", "B", "C")
SEEDS = (101, 202, 303)
FRAMES = ("I found the", "Look at the", "Maya saw the", "We noticed the")
ENDING = " in the picture."


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lexicon():
    rows = [line.strip("|").split("|") for line in PLAN.read_text().splitlines()
            if line.startswith("| ") and not line.startswith("| Class |")]
    labels = [row[0].strip() for row in rows]
    words = [w.strip() for row in rows for w in row[1:]]
    if len(set(labels)) != 8 or len(words) != 64 or len(set(words)) != 64:
        raise ValueError("Expected 8 disjoint sets of eight nouns")
    if any(len(row) != 9 for row in rows) or labels[1] != "Music":
        raise ValueError("Changed assignment")
    return labels, words


def make_prompts(words, tok):
    ids = [tok.encode(" " + w).ids for w in words]
    if any(len(i) != 1 for i in ids) or len({i[0] for i in ids}) != len(words):
        raise ValueError("Noun boundary differs")
    suffix = tok.encode(ENDING).ids
    prompts = []
    for prefix in FRAMES:
        frame = []
        start = [BOS] + tok.encode(prefix).ids
        if len(start) != 4 or len(suffix) != 4:
            raise ValueError("Frame length differs")
        for word, code in zip(words, ids):
            text = prefix + " " + word + ENDING
            row = [BOS] + tok.encode(text).ids
            if row != start + code + suffix or tok.decode(row[1:]) != text:
                raise ValueError(text)
            frame.append(row)
        prompts.append(frame)
    return torch.tensor(prompts), np.array(ids).ravel()


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-12)


def fold_scores(reference, queries, fold, *, adjust=False, scalar=False):
    """Input arrays are [class, fold, feature]. Return [test noun, class]."""
    keep = np.arange(reference.shape[1]) != fold
    ref = reference[:, keep]
    query = queries[:, fold]
    if scalar:
        return -np.abs(query - ref.mean(1).T)
    center = ref.mean(axis=(0, 1))
    means = unit(unit(ref - center).mean(1))
    q_center = queries[:, keep].mean(axis=(0, 1)) if adjust else center
    return np.einsum("qd,cd->qc", unit(query - q_center), means)


def evaluate(reference, queries, **opts):
    if reference.shape != queries.shape or reference.ndim != 3:
        raise ValueError("Reference and query shapes must agree")
    if not np.isfinite(reference).all() or not np.isfinite(queries).all():
        raise ValueError("Invalid input")
    if opts.get("scalar") and reference.shape[-1] != 1:
        raise ValueError("Expected one count per noun")
    predictions = np.stack([fold_scores(reference, queries, i, **opts)
                            for i in range(reference.shape[1])], axis=1)
    if not np.isfinite(predictions).all():
        raise ArithmeticError("Invalid similarities")
    winners = predictions == predictions.max(-1, keepdims=True)
    score = winners / winners.sum(-1, keepdims=True)
    credit = np.einsum("iji->ij", score)
    return {"accuracy": float(credit.mean()), "per_class": credit.mean(1).tolist(),
            "credit": credit.ravel().tolist(), "predicted": predictions.argmax(-1).ravel().tolist(),
            "ties": int((winners.sum(-1) > 1).sum())}


def baselines(codes, manifest):
    counts = []
    rows = []
    for stage in range(1, 5):
        path = p.DATA / f"train_{stage}.bin"
        if digest(path) != manifest["sha256"][path.name]:
            raise ValueError("Invalid training corpus")
        counts.append(np.bincount(np.fromfile(path, dtype="<u2"), minlength=p.VOCAB)[codes])
        by_stage = np.log1p(np.stack(counts, axis=-1)).reshape(8, 8, stage)
        total = np.log1p(np.sum(counts, axis=0)).reshape(8, 8, 1)
        results = dict(stage=stage, by_stage=evaluate(by_stage, by_stage),
                       total=evaluate(total, total, scalar=True))
        if stage == 4:
            seven = np.delete(by_stage, 1, axis=0)
            results["no_music"] = evaluate(seven, seven)
        rows.append(results)
    return np.stack(counts, axis=-1).tolist(), rows


def load(arm, seed, stage, sources, manifest):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = p.ProgressiveLM(arm, 64, 2 * stage if stage else 8).eval()
    if not stage:
        return net, None
    name = f"{arm}_{seed}_s{stage}"
    path = p.RUNS / "growing64" / (name + ".pt")
    audit = json.loads((p.RUNS / "context_check" / (name + ".json")).read_text())
    record = json.loads(path.with_suffix(".json").read_text())
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if audit["checkpoint_sha256"] != sha or record["targets"] != manifest["parts"][f"train_{stage}"]["tokens"]:
        raise ValueError("Missing or altered checkpoint")
    if any(sources[k] != v for k, v in record["sha256"].items()):
        raise ValueError("Changed training code or manifest")
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    for key, target in dict(kind=arm, seed=seed, stage=stage, width=64, depth=2 * stage).items():
        if record[key] != target or saved[key] != target:
            raise ValueError("Model identity mismatch")
    net.load_state_dict(saved["weights"], strict=True)
    if not torch.all(net.gain == 1) or any(not torch.isfinite(t).all() for t in net.state_dict().values()):
        raise ValueError("Incomplete or invalid checkpoint")
    return net, sha


@torch.inference_mode()
def read_states(net, prompts):
    ids = prompts.flatten(0, 1)
    layers, _ = net.encode(ids)
    states = [rms(net.embedding[ids]), *layers]
    rows = []
    for layer, state in enumerate(states):
        for where, index in (("noun", 4), ("period", 8)):
            features = state[:, index].double().numpy().reshape(4, 8, 8, -1)
            ref = features[:2].mean(0)
            query = features[2:].mean(0)
            row = dict(layer=layer, position=where, main=evaluate(ref, query),
                       adjusted=evaluate(ref, query, adjust=True))
            if layer == len(layers) and where == "period":
                row["no_music"] = evaluate(np.delete(ref, 1, axis=0), np.delete(query, 1, axis=0))
            if layer == 0 and where == "period" and row["main"]["accuracy"] != .125:
                raise AssertionError("Constant last token leaked a label")
            rows.append(row)
    return rows


def summarize(data):
    index = {(x["arm"], x["seed"], x["stage"], r["layer"], r["position"]): r
             for x in data["records"] for r in x["readouts"]}

    def scores(arm, pos="period", stage=4, layer=None, method="main", field="accuracy"):
        if layer is None:
            layer = 2 * stage if stage else 8
        return [index[arm, s, stage, layer, pos][method][field] for s in SEEDS]

    def pc(x):
        return f"{x:.1%}"

    def show(row):
        lines.append("| " + " | ".join(row) + " |")

    cnt = data["frequency"][-1]
    lines = ["# Can related nouns be recognized in a different sentence?", "",
             "An external classifier sees seven examples of each category. It must assign a different noun to one of eight categories in two new sentence frames. A word such as **apple** is familiar to the language model and excluded from the examples used to classify it. The classifier sees hidden states. It never asks the language model to print a category.", "",
             "## Final period, after all four lessons", "",
             "The four tokens after the noun are always “in the picture.” The main score reads the last period at layer eight. Each run scores 64 nouns. All four models see the same words and prompts. Seeds are 101, 202 and 303. The other columns show the untrained reference, a sensitivity check allowing adjustment to the new sentence frames, and a seven-class check excluding musical instruments.", "",
             "| Model | Seed 101 | Seed 202 | Seed 303 | Mean | Untrained | Adjusted | Without music |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        values = scores(arm)
        show([arm, *map(pc, values), pc(mean(values)), pc(mean(scores(arm, stage=0))),
              pc(mean(scores(arm, method="adjusted"))), pc(mean(scores(arm, method="no_music")))])
    lines += ["", f"Chance is 12.5% with eight categories and 14.3% with seven. Total training frequency gives {pc(cnt['total']['accuracy'])}. Four counts, one per lesson, give **{pc(cnt['by_stage']['accuracy'])}**, or {pc(cnt['no_music']['accuracy'])} after removing music. A single frequent phrase, “a musical instrument”, recurs across all eight music words.", "",
              "## Same words across stages", "",
              "These columns use the final layer at each training stage. Both training exposure and network depth change. The count control uses only the lessons completed so far.", "",
              "| Readout | 2 layers | 4 layers | 6 layers | 8 layers |",
              "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        for pos in ["noun", "period"]:
            show([f"{arm} · {pos}"] + [pc(mean(scores(arm, pos, s))) for s in range(1, 5)])
    show(["Counts by lesson"] + [pc(x["by_stage"]["accuracy"]) for x in data["frequency"]])
    lines += ["", "## Inside the final network", "",
              "Every column now uses the same checkpoint. Zero denotes the input embedding. A common period before any layer contains no information about the preceding noun.", "",
              "| State | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |", "|---|" + "---:|" * 9]
    for arm in ARMS:
        for pos in ["noun", "period"]:
            show([f"{arm} · {pos}"] + [pc(mean(scores(arm, pos, layer=i))) for i in range(9)])
    lines += ["", "## Which categories drive the result?", "",
              "Mean fraction correct at the final period. Each category contains eight nouns.", "",
              "| Model | " + " | ".join(data["labels"]) + " |", "|---|" + "---:|" * 8]
    for arm in ARMS:
        show([arm] + list(map(pc, np.mean(scores(arm, field="per_class"), axis=0))))
    show(["Counts by lesson"] + list(map(pc, cnt["by_stage"]["per_class"])))
    lines += ["", "The vocabulary is small and the groups are hand-selected. Frequency, familiar phrases and word ambiguity can all affect these numbers. A decoder outside the network can recover a signal that the model itself never uses. The test cannot isolate concept neurons or establish causal reasoning.", "",
              "[Fixed protocol and word list](../../NOUN_PROBE.md) · [Every noun, layer, seed and hash](results.json) · [Source](../../noun_probe.py)", "",
              "Each prediction is the index of the highest score in the displayed class order, starting at zero. Ties store the first index for reference and receive fractional credit. The seven-class control omits music from both the class list and the flattened, class-ordered word list.", ""]
    return "\n".join(lines)


def run():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    with (OUT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dest = OUT / "results.json"
        paths = [PLAN, p.ROOT / "noun_probe.py", p.ROOT / "network.py",
                 p.ROOT / "progression.py", p.DATA / "manifest.json", p.DATA / "tokenizer.json"]
        sources = {path.name: digest(path) for path in paths}
        if dest.exists():
            data = json.loads(dest.read_text())
            if data["sources"] != sources:
                raise RuntimeError("Keep different probe versions in separate directories")
        else:
            labels, words = lexicon()
            manifest = json.loads((p.DATA / "manifest.json").read_text())
            if sources["tokenizer.json"] != manifest["sha256"]["tokenizer.json"]:
                raise ValueError("Invalid tokenizer")
            prompts, codes = make_prompts(words, Tokenizer.from_file(str(p.DATA / "tokenizer.json")))
            counts, freq = baselines(codes, manifest)
            data = dict(labels=labels, words=words, sources=sources, prefixes=FRAMES,
                        suffix=ENDING, token_ids=codes.tolist(), counts=counts,
                        frequency=freq, records=[], torch=str(torch.__version__), numpy=np.__version__)
            for arm in ARMS:
                for seed in SEEDS:
                    for stage in range(5):
                        net, sha = load(arm, seed, stage, sources, manifest)
                        data["records"].append(dict(arm=arm, seed=seed, stage=stage,
                            checkpoint_sha256=sha, readouts=read_states(net, prompts)))
            p.write_json(dest, data)
        (OUT / "README.md").write_text(summarize(data))
        print(OUT / "README.md")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, action="store_true")
    cli.parse_args()
    run()
