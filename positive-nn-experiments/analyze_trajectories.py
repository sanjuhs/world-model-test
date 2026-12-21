#!/usr/bin/env python3
"""Zero-cost local depth-trajectory audit utility for Experiment 2 JSONL prediction files.

Reads `exp2_predictions_<variant>.jsonl` files and reports:
  - Per-tier & per-layer exact match curves
  - Wrong -> Right recovery transitions across depth
  - Right -> Wrong regression ("overthinking") transitions across depth
  - Distribution of layer-of-first-correct-answer
  - Sample flipped trajectories for qualitative inspection

Run:
    python3 positive-nn-experiments/analyze_trajectories.py --results-dir <path/to/results>
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List


def audit_jsonl(path: Path) -> Dict[str, object]:
    records = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not records:
        return {"file": str(path), "count": 0}

    n_layers = len(records[0]["correct"])
    by_tier: Dict[str, List[dict]] = defaultdict(list)
    for rec in records:
        by_tier[rec["tier"]].append(rec)

    tier_summary: Dict[str, object] = {}
    for tier, items in sorted(by_tier.items()):
        n = len(items)
        layer_acc = [
            round(sum(1 for it in items if it["correct"][l]) / max(1, n), 4)
            for l in range(n_layers)
        ]
        wrong_to_right = 0
        right_to_wrong = 0
        ever_correct = 0
        adj_wrong_to_right = 0
        adj_right_to_wrong = 0
        prompts_with_any_mid_regression = 0
        per_step_w2r = [0 for _ in range(max(0, n_layers - 1))]
        per_step_r2w = [0 for _ in range(max(0, n_layers - 1))]
        first_correct_hist: Counter[int] = Counter()
        regressions_examples: List[dict] = []

        for it in items:
            c = it["correct"]
            if any(c):
                ever_correct += 1
                first_l = c.index(True) + 1
                first_correct_hist[first_l] += 1
            if (not c[0]) and c[-1]:
                wrong_to_right += 1
            if any(c[:-1]) and (not c[-1]):
                right_to_wrong += 1

            had_mid_reg = False
            for l in range(n_layers - 1):
                if (not c[l]) and c[l + 1]:
                    adj_wrong_to_right += 1
                    per_step_w2r[l] += 1
                elif c[l] and (not c[l + 1]):
                    adj_right_to_wrong += 1
                    per_step_r2w[l] += 1
                    had_mid_reg = True
            if had_mid_reg:
                prompts_with_any_mid_regression += 1
                if len(regressions_examples) < 3:
                    regressions_examples.append({
                        "prompt_id": it["prompt_id"],
                        "expected": it["expected"],
                        "answers": it["answers"],
                        "correct": c,
                    })

        tier_summary[tier] = {
            "n_prompts": n,
            "layer_exact_match": layer_acc,
            "ever_correct_frac": round(ever_correct / max(1, n), 4),
            "l1_wrong_to_final_right": wrong_to_right,
            "earlier_right_to_final_wrong_regressions": right_to_wrong,
            "adjacent_wrong_to_right_transitions": adj_wrong_to_right,
            "adjacent_right_to_wrong_transitions": adj_right_to_wrong,
            "prompts_with_any_mid_regression": prompts_with_any_mid_regression,
            "per_transition_flips": [
                {
                    "from_layer": l + 1,
                    "to_layer": l + 2,
                    "wrong_to_right": per_step_w2r[l],
                    "right_to_wrong": per_step_r2w[l],
                }
                for l in range(max(0, n_layers - 1))
            ],
            "first_correct_layer_hist": {str(k): v for k, v in sorted(first_correct_hist.items())},
            "sample_regressions": regressions_examples,
        }

    return {
        "file": path.name,
        "variant": records[0].get("variant", path.stem),
        "n_prompts": len(records),
        "n_layers": n_layers,
        "tiers": tier_summary,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Audit per-layer prediction trajectories from Exp 2 JSONL files")
    p.add_argument("--results-dir", required=True, help="Directory containing exp2_predictions_*.jsonl")
    p.add_argument("--out", default=None, help="Optional output JSON path")
    args = p.parse_args()

    rdir = Path(args.results_dir)
    files = sorted(rdir.glob("exp2_predictions_*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No exp2_predictions_*.jsonl files found in {rdir}")

    report = {f.stem: audit_jsonl(f) for f in files}
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
