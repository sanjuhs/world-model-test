"""Reduce matched, calibrated two-rail bench traces. Python standard library only."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

FIELDS = ("pair fixture workload calibration_id window t_ps source_V source_A "
          "sink_V sink_A expected_bits attempted_bits verified_bits discarded_bits "
          "error_events").split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_windows(stream):
    reader = csv.DictReader(stream, strict=True)
    require(reader.fieldnames == FIELDS, "expected the exact capture.csv header")
    windows = {}
    conditions = set()
    for row in reader:
        try:
            require(None not in row and all(x and x.strip() for x in row.values()),
                    "missing or extra field")
            pair, path, workload, calibration, phase = (row[k].strip() for k in FIELDS[:5])
            require(path in ("A", "B", "C") and phase in (
                        "active", "quiet", "quiet_before", "quiet_after"),
                    "unknown fixture or window")
            t = int(row["t_ps"])
            v1, i1, v2, i2 = (float(row[k]) for k in FIELDS[6:10])
            power = (v1 * i1, v2 * i2)
            require(v1 > 0 and v2 > 0 and all(map(math.isfinite, power)),
                    "invalid rail sample")
            goal, tried, good, lost, errors = (int(row[k]) for k in FIELDS[10:])
            counts = (tried, good, lost, errors)
            require(goal > 0 and 0 <= good <= goal and min(counts) >= 0 and
                    tried == good + lost, "inconsistent payload counters")
            conditions.add((workload, calibration, goal))
            key = pair, path, phase
            if key not in windows:
                require(t == 0 and not any(counts), "start time and counters must be zero")
                energy = (0., 0.)
            else:
                prev, old_power, old_counts, old_energy = windows[key]
                require(t > prev and all(x >= y for x, y in zip(counts, old_counts)),
                        "time must increase and counters cannot go backwards")
                # W × ps = pJ. Integrate each instantaneous V*I product.
                energy = tuple(e + (t - prev) * (p + q) / 2
                               for e, p, q in zip(old_energy, old_power, power))
            windows[key] = (t, power, counts, energy)
        except ValueError as exc:
            raise ValueError(f"line {reader.line_num} — {exc}") from exc
    require(len(conditions) == 1, "supply one nonempty matched workload, calibration and goal")
    return windows, conditions.pop()


def summarize(stream):
    windows, (workload, calibration, goal) = read_windows(stream)
    pairs = sorted({key[0] for key in windows})
    paths = "ABC" if any(key[1] == "A" for key in windows) else "BC"
    require(len(pairs) >= 2, "need at least two independent matched repeats")
    quiet = ("quiet",) if any(k[2] == "quiet" for k in windows) else (
        "quiet_before", "quiet_after")
    require({k[2] for k in windows} == {"active", *quiet}, "inconsistent quiet windows")
    durations = {}
    runs = {}
    for pair in pairs:
        runs[pair] = {}
        for path in paths:
            values = {}
            for phase in ("active", *quiet):
                key = pair, path, phase
                require(key in windows, f"missing window {key}")
                t, _, counters, (src, sink) = windows[key]
                require(t > 0 and t == durations.setdefault(phase, t),
                        f"short or unmatched duration {key}")
                require(min(src, sink) >= 0 and math.isfinite(src + sink),
                        f"check net rail energy and polarity {key}")
                values[phase] = dict(duration_ps=t, source_pJ=src, sink_pJ=sink,
                                     mean_W=(src + sink) / t)
                if phase != "active":
                    require(not any(counters), f"quiet traffic {key}")
                else:
                    tried, good, lost, errors = counters
                    require(good == goal, f"incomplete verified workload {key}")
                    values.update(attempted_bits=tried, verified_bits=good,
                                  discarded_bits=lost, error_events=errors,
                                  verified_Gbps=1000 * good / t,
                                  total_pJ_bit=(src + sink) / good)
            values["quiet_W"] = statistics.mean(values[k]["mean_W"] for k in quiet)
            values["dynamic_pJ_bit"] = (values["total_pJ_bit"] -
                                        values["quiet_W"] * durations["active"] / goal)
            runs[pair][path] = values

    deltas = {}
    for plus, minus in (("C", "B"), ("B", "A"), ("C", "A")):
        if minus not in paths:
            continue
        summary = {}
        for metric in ("total_pJ_bit", "dynamic_pJ_bit"):
            paired = {p: runs[p][plus][metric] - runs[p][minus][metric] for p in pairs}
            sd = statistics.stdev(paired.values())
            summary[metric] = dict(by_pair=paired, mean=statistics.mean(paired.values()),
                                   sample_sd=sd, standard_error=sd / math.sqrt(len(pairs)))
        deltas[f"{plus}-{minus}"] = summary
    return dict(workload=workload, calibration_id=calibration, repeats=len(pairs),
                runs=runs, deltas=deltas)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    try:
        with args.capture.open(newline="", encoding="utf-8-sig") as stream:
            print(json.dumps(summarize(stream), indent=2, allow_nan=False))
    except (ValueError, OSError, csv.Error, OverflowError) as exc:
        parser.error(str(exc))
