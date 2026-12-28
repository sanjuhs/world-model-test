"""Replay the Track 11 sampler at committed shard lengths, without corpus contents."""
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

def replay(lengths, bs):
    weights1 = dict(stage1_easy=0.60, general_edu=0.40)
    weights2 = dict(general_edu=0.65, domain_medicine=0.12, domain_aerospace=0.12, domain_astrophysics=0.11)
    weights3 = dict(general_edu=0.55, domain_medicine=0.10, domain_aerospace=0.10, domain_astrophysics=0.10, stage3_reasoning=0.15)
    rng = random.Random(101 * 1009 + 17)
    windows = []
    # Frozen version of the old sampler at 5d65c72. Each microbatch drew all
    # domain choices before its offsets. Changing its size interleaved RNG calls.
    for steps, weights, context in [(2000, weights1, 256), (5500, weights2, 512), (2500, weights3, 512)]:
        probs = [w / sum(weights.values()) for w in weights.values()]
        for _ in range(steps * (32 // bs)):
            for name in rng.choices(list(weights), weights=probs, k=bs):
                start = rng.randint(0, lengths[name] - context - 2)
                windows.append((name, start, context))
    observed, unique, ends = defaultdict(int), defaultdict(int), defaultdict(int)
    for name, start, length in sorted(windows):
        observed[name] += length
        unique[name] += max(0, start + length - max(ends[name], start))
        ends[name] = max(ends[name], start + length)
    assert sum(observed.values()) == 147456000
    return dict(windows=len(windows), distinct_windows=len(set(windows)), total=sum(observed.values()),
                distinct_positions=sum(unique.values()), draws=observed, distinct=unique), set(windows)


if __name__ == "__main__":
    manifest = json.loads((HERE.parent / "positive_lab/runs/track11/real_corpus_med250_manifest.json").read_text())
    lengths = {s: manifest["shards"]["train_" + s]["tokens"] for s in manifest["slices"]}
    a, aw = replay(lengths, 8)
    b, bw = replay(lengths, 16)
    output = dict(lengths=lengths, microbatch8=a, microbatch16=b, shared_distinct_windows=len(aw & bw))
    if output != json.loads((HERE / "sampler.json").read_text()):
        raise ValueError("Historical sampler replay disagrees with sampler.json")
    print(f"Shared distinct training windows in simulation: {len(aw & bw):,}")
