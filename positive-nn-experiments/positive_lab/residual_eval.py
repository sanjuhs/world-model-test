"""Frozen validation-only analysis of the paired update rules in RESIDUAL.md.

Run .venv/bin/python -B -m positive_lab.residual_eval --run after training.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean

import torch

from curriculum import loader
from . import final_exam as fe, hill_eval as he, progression as p, qa_exam as qa, residual_lm as lm

OUT = p.RUNS / "residual_eval"
SEEDS = (101, 202, 303)
NEW = ("small_C", "divide_C", "both_C")
REFERENCES = ("linear_C", "signed")
ARMS = ("linear_C", *NEW, "signed")
STEPS = (1076, 1712, 2432, 2882)
COMPARISONS = (("both_C", "linear_C"), ("small_C", "linear_C"), ("divide_C", "linear_C"),
               ("both_C", "small_C"), ("both_C", "divide_C"))
MIN_REDUCTION = .05


def require(ok, message):
    if not ok:
        raise fe.Locked(message)


def required():
    """Gate data loading on all 36 completed stages, including all nine finals."""
    require(lm.SEEDS == SEEDS and lm.SETTINGS == {
        "small_C": (.25, False), "divide_C": (1., True), "both_C": (.25, True)},
        "Residual study configuration changed")
    files = [lm.OUT/"sources.json", he.OUT/"summary.json"]
    paths = {}
    for arm in NEW:
        for seed in SEEDS:
            for stage in fe.STAGES:
                stem = p.checkpoint_path(lm.OUT, arm, seed, stage)
                files += [stem.with_suffix(".pt"), stem.with_suffix(".json"), lm.OUT/"checks"/f"{stem.name}.json"]
                if stage == 4:
                    paths[arm, seed] = stem.with_suffix(".pt")
    missing = [f"{f.parent.name}/{f.name}" for f in files if not f.is_file()]
    require(not missing, f"Missing {len(missing)} required files. " + ", ".join(missing[:9]))
    return paths


def context(manifest, signature):
    recorded = json.loads((lm.OUT/"sources.json").read_text())
    require(recorded == lm.sources(), "Residual training source hash mismatch")
    # The Hill context fingerprints exactly these validation batches and QA scoring rules.
    previous = he.inputs(manifest, signature)
    training = {f"train_{s}.{ext}": fe.sha(loader.DATA/f"train_{s}.{ext}")
                for s in fe.STAGES for ext in ("jsonl", "bin")}
    require(all(v == manifest["sha256"][k] for k,v in training.items()), "Bigram training input changed")
    return dict(split="val", manifest_sha256=signature, validation=previous,
                training_sources=recorded, evaluator_sha256=fe.sha(Path(__file__)),
                hill_summary_sha256=fe.sha(he.OUT/"summary.json"), train_sha256=training,
                unigram_alpha=fe.ALPHA, bigram_prior_mass=fe.PRIOR)


def check_stage(r, manifest, ctx, arm, seed, stage):
    cfg = r["settings"]
    name = f"{arm}_{seed}_s{stage}"
    require((r["kind"],r["seed"],r["stage"],r["width"],r["depth"],r["parameters"]) ==
            (arm,seed,stage,64,2*stage,524289+66048*stage), f"Wrong stage identity {name}")
    settings = dict(limit=None, tag="residual64", width=64, stages=4, fixed_depth=0, batch=fe.BATCH,
                    lr=.003, final_only=False, seeds=[seed])
    require(all(cfg[k] == v for k,v in settings.items()) and set(cfg["kinds"]) == set(NEW),
            f"Wrong training settings {name}")
    targets = manifest["parts"][f"train_{stage}"]["tokens"]
    require(r["targets"] == r["history"][-1]["tokens"] == targets and
            r["history"][-1]["step"] == r["steps"] == STEPS[stage-1] and
            r["validation"]["targets"] == manifest["parts"][f"val_{stage}"]["tokens"] and
            len(r["validation"]["layers"]) == stage*2, f"Incomplete stage {name}")
    require(all(r["sha256"][k] == ctx["training_sources"][k]
                for k in ("progression.py","network.py","manifest.json")), f"Stale stage sources {name}")


def check_ranges(audit, arm, seed, stage):
    require((audit["arm"],audit["seed"],audit["stage"]) == (arm,seed,stage)
            and 0 < audit["rows"] <= 2*fe.BATCH, "Wrong replay identity or row count")
    ops = audit["forward"]
    require({"exp", "matmul", "div", "square", "sqrt"} <= set(ops) and
            all(o["calls"] > 0 and 0 <= o["low"] <= o["high"] < math.inf for o in ops.values()),
            f"Invalid forward ranges {arm} {seed} stage {stage}")


def load_new(path, arm, seed, manifest, ctx):
    blob = path.read_bytes()
    signature = hashlib.sha256(blob).hexdigest()
    hashes = {"sources.json":fe.sha(path.parent/"sources.json")}
    elapsed = 0.
    for stage in fe.STAGES:
        meta = path.with_name(f"{arm}_{seed}_s{stage}.json")
        raw = meta.read_bytes()
        hashes[meta.name] = hashlib.sha256(raw).hexdigest()
        r = json.loads(raw)
        check_stage(r, manifest, ctx, arm, seed, stage)
        checkpoint = signature if stage == 4 else fe.sha(meta.with_suffix(".pt"))
        he.check_replay(meta, checkpoint, hashes)
        audit = json.loads((meta.parent/"checks"/meta.name).read_text())
        check_ranges(audit, arm, seed, stage)
        elapsed += r["elapsed"]
    state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    require(all(state[k] == r[k] for k in ("kind","seed","stage","width","depth")),
            f"Checkpoint identity mismatch {path.name}")
    net = lm.ResidualLM(arm, 64, 8).eval()
    net.load_state_dict(state["weights"], strict=True)
    he.validate_state(net, positive=True)
    require(sum(x.numel() for x in net.parameters()) == r["parameters"]
            and all((b.scale, b.divide) == lm.SETTINGS[arm] for b in net.layers),
            f"Model configuration mismatch {path.name}")
    return net, dict(group="residual64", model=arm, seed=seed, width=64, depth=8,
                     parameters=r["parameters"], final_only=False, fixed_depth=0,
                     checkpoint_sha256=signature, stage_sha256=hashes,
                     recorded_stage4_ce=r["validation"]["layers"][-1]["ce"], training_seconds=elapsed)


def references(ctx):
    """Reuse only the six unchanged validation results, without another forward pass."""
    blob = (he.OUT/"summary.json").read_bytes()
    require(hashlib.sha256(blob).hexdigest() == ctx["hill_summary_sha256"], "Hill summary changed")
    old = json.loads(blob)
    require(old["inputs"] == ctx["validation"], "Hill validation inputs or measurement code changed")
    rows = [r for r in old["checkpoints"] if r["model"]["model"] in REFERENCES]
    keys = {(r["model"]["model"],r["model"]["seed"]) for r in rows}
    require(len(rows) == 6 and keys == {(a,s) for a in REFERENCES for s in SEEDS},
            "Incomplete Hill reference cohort")
    for rec in rows:
        meta = rec["model"]
        arm, seed = meta["model"], meta["seed"]
        folder = p.RUNS / he.tag(arm)
        pt = folder / f"{arm}_{seed}_s4.pt"
        require(meta["group"] == folder.name and meta["checkpoint_sha256"] == fe.sha(pt),
                f"Reference checkpoint changed {pt.name}")
        hashes = meta["stage_sha256"]
        require(all(f"{arm}_{seed}_s{i}.json" in hashes for i in fe.STAGES) and
                all(fe.sha(folder/k) == v for k,v in hashes.items()), f"Changed reference metadata {pt.name}")
        stage4 = json.loads(pt.with_suffix(".json").read_text())
        require(stage4["validation"]["layers"][-1]["ce"] == meta["recorded_stage4_ce"],
                f"Changed reference CE {pt.name}")
    return rows


def bigram(batches, manifest):
    """The earlier calibration split gives no four-lesson breakdown on all targets."""
    train = (pair for stage in fe.STAGES for pair in loader.batches(stage,"train",batch_size=256,context=128))
    counts = fe.Counts(train)
    require(counts.tokens == manifest["totals"]["train"]["tokens"], "Bigram target count mismatch")
    return fe.evaluate(batches, counts=counts, conditional=True)


def cached(ctx, meta, compute):
    """Separate cache keyed by all inputs. No writes to the Hill evaluation tree."""
    key = hashlib.sha256(json.dumps([ctx,meta],sort_keys=True).encode()).hexdigest()
    path = OUT/"cache"/f"{meta['model']}_{meta.get('seed', 'all')}.json"
    if path.is_file():
        record = json.loads(path.read_text())
        if record["key"] == key:
            return record["scores"]
    scores = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    p.write_json(path, dict(key=key,scores=scores))
    return scores


def validate_language(language, manifest):
    require(set(language["stages"]) == {str(i) for i in fe.STAGES}, "Missing validation lesson")
    def check_summary(row, parts):
        for label, cols in fe.summary(parts).items():
            for k,v in cols.items():
                actual = row[label][k]
                require(actual == v or (actual is not None and v is not None and
                                        math.isclose(v, actual, rel_tol=1e-10, abs_tol=1e-10)),
                        f"Incorrect {label} {k}")
    for i in fe.STAGES:
        row = language["stages"][str(i)]
        require(row["all"]["tokens"] == manifest["parts"][f"val_{i}"]["tokens"] ==
                row["prose"]["tokens"] + row["exercises"]["tokens"], "Validation mask mismatch")
        check_summary(row, [row])
    check_summary(language["aggregate"], list(language["stages"].values()))


def validate_record(row, manifest, n, groups):
    scores, model = row["scores"], row["model"]
    validate_language(scores["language"], manifest)
    qa_all, active = scores["qa"]["all"], scores["activity"]
    require(scores["frozen"] and (qa_all["n"],qa_all["groups"]) == (n,groups) and
            qa_all["hits"]/n == qa_all["exact"] and qa_all["group_hits"]/groups == qa_all["group_exact"],
            "QA denominator or frozen state mismatch")
    require(active["positions"] == manifest["parts"]["val_4"]["tokens"] and
            len(active["layers"]) == 8 and active["units"] == (1024 if model["model"]=="signed" else 2560)
            and all(sum(l[k] for l in active["layers"]) == active[k] for k in ("silent","low_sd","units")),
            "Invalid fourth-stage activity")
    require(abs(he.fields(scores)["stage4_ce"] - model["recorded_stage4_ce"]) <= 1e-5,
            f"Stage-four replay failed for {model['model']} {model['seed']}")


def aggregate(records):
    by = {(r["model"]["model"],r["model"]["seed"]):he.fields(r["scores"]) for r in records}
    require(len(records) == len(by) and set(by)=={(a,s) for a in ARMS for s in SEEDS},
            "A complete paired cohort is required")
    means = {a:{k:mean(by[a,s][k] for s in SEEDS) for k in by[a,SEEDS[0]]} for a in ARMS}
    comparisons = []
    for a,b in COMPARISONS:
        values = {str(s):by[a,s]["stage4_ce"] - by[b,s]["stage4_ce"] for s in SEEDS}
        comparisons.append(dict(arm=a, reference=b, by_seed=values, mean=mean(values.values()),
                                lower=sum(v<0 for v in values.values()), tied=sum(v==0 for v in values.values()),
                                higher=sum(v>0 for v in values.values())))
    interaction = {str(s): (by["both_C",s]["stage4_ce"] - by["small_C",s]["stage4_ce"])
                           - (by["divide_C",s]["stage4_ce"] - by["linear_C",s]["stage4_ce"]) for s in SEEDS}
    return means, comparisons, dict(by_seed=interaction, mean=mean(interaction.values()))


def decision(comparisons):
    c = next(c for c in comparisons if (c["arm"],c["reference"]) == ("both_C","linear_C"))
    enough = c["mean"] <= -MIN_REDUCTION or math.isclose(c["mean"],-MIN_REDUCTION,abs_tol=1e-12,rel_tol=0.)
    return dict(comparison="both_C minus linear_C", required_reduction=MIN_REDUCTION,
                mean_delta=c["mean"], lower_seeds=c["lower"], met=c["lower"] == len(SEEDS) and enough)


def markdown(report):
    first = report["checkpoints"][0]["scores"]
    count = first["language"]["aggregate"]
    q = first["qa"]["all"]
    primary = report["primary"]
    big = report["bigram"]
    verdict = "met" if primary["met"] else "did not meet"
    lines = ["# Changing two nonnegative residual updates", "",
             f"**The combined change {verdict} the [prespecified criterion](../../RESIDUAL.md).** "
             f"Fourth-lesson validation loss fell in {primary['lower_seeds']}/3 matched runs. "
             f"The mean change was {primary['mean_delta']:+.6f} nats per token. "
             "The rule requires lower loss for all three seeds and a mean reduction of at least 0.05.", "",
             "Compared with `linear_C`, `small_C` multiplies the attention update by 0.25. "
             "The `divide_C` model replaces the additive feedforward update with division. "
             "The `both_C` model makes both changes. Neural scores use the final exit of "
             "the frozen eight-layer checkpoint. The two reference models reuse the verified "
             "[Hill validation records](../hill_eval/README.md).", "",
             "## Fourth-lesson loss changes", "",
             "Differences use the same seed and are in nats per token. Negative favors the first model. "
             "The interaction is the effect of division with reduced attention minus its effect with full attention.", "",
             "| First | Reference | 101 | 202 | 303 | Mean |",
             "|---|---|---:|---:|---:|---:|"]
    for c in report["comparisons"] + [dict(arm="Interaction",reference="—", **report["interaction"])]:
        vals = [c["by_seed"][str(s)] for s in SEEDS] + [c["mean"]]
        lines.append(f"| {c['arm']} | {c['reference']} | " + " | ".join(f"{v:+.6f}" for v in vals) + " |")
    lines.extend(["", "## Means across three seeds", "",
                  f"All models scored {count['all']['tokens']:,} validation targets, including "
                  f"{count['prose']['tokens']:,} prose and {count['exercises']['tokens']:,} exercise tokens. "
                  "Exercises include prompts, answers and writing. Perplexity pools loss by token within a run "
                  "before exponentiation and averages the three resulting values. Lower is better.", "",
                  "| Model | All PPL | Prose PPL | Exercise PPL | Lesson 4 PPL | Exact | Whole groups | Silent | Low SD |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for arm, m in report["means"].items():
        cols = [f"{m[k]:.3f}" for k in ("all_ppl","prose_ppl","exercise_ppl","stage4_ppl")]
        cols.extend(f"{m[k]:.2%}" for k in ("exact","group_exact","silent","low_sd"))
        lines.append("| " + " | ".join([arm,*cols]) + " |")
    vals = [big["aggregate"][k]["ppl"] for k in ("all","prose","exercises")]
    vals.append(big["stages"]["4"]["all"]["ppl"])
    lines.append("| Bigram | " + " | ".join(f"{v:.3f}" for v in vals) + " | — | — | — | — |")
    lines.extend(["", "The bigram uses the same valid targets and all 10,001,748 training transitions. "
                  "Each record starts with BOS and ends with a scored EOS. The unigram adds 0.5 per token type. "
                  "Each previous-token row adds ten observations distributed according to that unigram. "
                  "There is one deterministic estimate and no fitted temperature.", "",
                  "## All validation lessons by checkpoint", "",
                  f"Exact hits count all {q['n']:,} short questions. A group succeeds only if every answer "
                  f"in it is exact, across {q['groups']} matched groups. Greedy exact match checks every next "
                  "token along the correct prefix, including punctuation and the end marker. No choices are supplied.", "",
                  "| Model | Seed | PPL 1 | PPL 2 | PPL 3 | PPL 4 | CE 4 | All PPL | Prose | Exercises | Hits | Groups | Silent | Low SD | Units |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in report["checkpoints"]:
        meta,scores = row["model"],row["scores"]
        v, activity, qa_all = he.fields(scores), scores["activity"], scores["qa"]["all"]
        parts = [f"{scores['language']['stages'][str(i)]['all']['ppl']:.3f}" for i in fe.STAGES]
        lines.append(f"| {meta['model']} | {meta['seed']} | " + " | ".join(parts) +
                     f" | {v['stage4_ce']:.6f} | {v['all_ppl']:.3f} | {v['prose_ppl']:.3f} | "
                     f"{v['exercise_ppl']:.3f} | {qa_all['hits']} | {qa_all['group_hits']} | "
                     f"{activity['silent']} | {activity['low_sd']} | {activity['units']} |")
    parts = [f"{big['stages'][str(i)]['all']['ppl']:.3f}" for i in fe.STAGES]
    lines.append("| Bigram | — | " + " | ".join(parts) + f" | {big['stages']['4']['all']['ce']:.6f} | "
                 + " | ".join(f"{v:.3f}" for v in vals[:3]) + " | — | — | — | — | — |")
    worst = max(abs(he.fields(r["scores"])["stage4_ce"] - r["model"]["recorded_stage4_ce"])
                for r in report["checkpoints"])
    lines.extend(["", "## Limits and checks", "",
                  "Unit statistics use only scored positions in lesson four. Silent units never exceeded 0.000001. "
                  "Low SD means a population standard deviation below 0.00001. These counts can overlap. "
                  "A unit can be active without contributing useful information.", "",
                  "All 36 new stage records passed the checkpoint and source checks. The saved forward audits "
                  "cover the first and last validation batches of each stage. "
                  f"The largest absolute discrepancy against recorded fourth-lesson loss was {worst:.3g} nats. "
                  "Only three matched seeds and a previously examined validation set are available. "
                  "Template shortcuts can inflate exact answers. Independent evaluation is still needed.", "",
                  "[Raw results and hashes](summary.json) · [Evaluator](../../residual_eval.py) · "
                  "[Training code](../../residual_lm.py)", ""])
    return "\n".join(lines)


def evaluate():
    paths = required()
    manifest_path = loader.DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    ctx = context(manifest, fe.sha(manifest_path))
    # Verify every checkpoint and replay before preparing prompts or scoring anything.
    old = references(ctx)
    models = [load_new(path,arm,seed,manifest,ctx) for (arm,seed),path in paths.items()]
    batches = {i:p.dataset(i,"val",fe.BATCH) for i in fe.STAGES}
    rows = list(qa.records("val",manifest))
    groups = len({r["group"] for r in rows if r.get("group")})
    require((len(rows),groups)==(3088,189), "Wrong validation QA coverage")
    for item in old:
        validate_record(item,manifest,len(rows),groups)
    prepared = qa.prepare(rows)
    baseline = cached(ctx, dict(model="bigram"), lambda:bigram(batches,manifest))
    validate_language(baseline,manifest)
    results = list(old)
    for net,meta in models:
        scores = cached(ctx,meta,lambda:he.measure(net,batches,rows,prepared))
        entry = dict(model=meta,scores=scores)
        validate_record(entry,manifest,len(rows),groups)
        results.append(entry)
        print(meta["model"],meta["seed"],"validation complete",flush=True)
    results.sort(key=lambda r:(ARMS.index(r["model"]["model"]),r["model"]["seed"]))
    means, comparisons, interaction = aggregate(results)
    report = dict(inputs=ctx, checkpoints=results, means=means, comparisons=comparisons,
                  interaction=interaction, primary=decision(comparisons), bigram=baseline)
    content = markdown(report)
    p.write_json(OUT/"summary.json",report)
    tmp = OUT/"README.pending"
    tmp.write_text(content,encoding="utf-8")
    tmp.replace(OUT/"README.md")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true",required=True)
    parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    try:
        with (OUT/".run.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            evaluate()
    except BlockingIOError:
        parser.exit(2,"Another residual validation process is running.\n")
    except fe.Locked as error:
        parser.exit(2,f"Residual validation locked. {error}\n")


if __name__ == "__main__":
    main()
