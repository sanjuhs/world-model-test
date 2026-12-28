"""Matched raw and reversible coding transients on the two-lane DDR circuit."""
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import coding

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analog"))
import link


def levels(c):
    original = coding.load(c.traffic)[c.byte_index:c.byte_index+c.nbytes]
    words = coding.transform(original, c.series, False)
    assert coding.transform(words, c.series, False, True) == original
    uis = np.frombuffer(b"".join(words), dtype=np.uint8)
    return ((uis[:, None] >> np.arange(c.lane, c.lane+2)) & 1).astype(int)


def run(c):
    r = link.analyze(c, *link.simulate(c))
    r["periodic_changes_per_bit"] = r["transitions"] / r["checked"]
    print(c.lane, c.series, r["transitions"], r["total_fJ"], r["pass_screen"], flush=True)
    return r


if __name__ == "__main__":
    link.base.fetch(link.CACHE)
    cases = [link.Case(series=code, traffic="quantized", nbytes=16, lane=lane,
                       skew_ps=-100, mux=True, gbps=2, vio=.30, pF=.8)
             for lane in (0, 2, 4, 6) for code in ("raw", "gray_plane")]
    for c in cases[::2]:
        np.testing.assert_array_equal(levels(c), link.payload(c))
    # Inject the encoded levels into the existing runner, leaving the circuit,
    # local edge alignment, rail accounting and guards untouched.
    with patch.object(link, "payload", levels), ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(run, cases))
    with (HERE/"spice.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
