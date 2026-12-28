"""Pack the reader traces and compute every expected running sum independently."""
import csv
from pathlib import Path
import random


def signed(n, width):
    return n if n < (1 << (width - 1)) else n - (1 << width)


def vectors():
    src = Path(__file__).resolve().parents[2] / "experiments/data/slice_payloads.csv"
    with src.open() as f:
        rows = list(csv.DictReader(f))
    for family, mode in [("random", "random"), ("quantized", "correlated")]:
        rng = random.Random(419)
        trace = [row for row in rows if row["traffic"] == family]
        assert len(trace) == 1024
        with open(mode + ".hex", "w") as out:
            for i, row in enumerate(trace):
                assert int(row["byte_index"]) == i
                for shift in (0, 4):
                    if i % 256 == 0 and shift == 0:
                        acc = 0
                    weights = [(int(row[f"lane{j}"]) >> shift) & 15 for j in range(8)]
                    activations = [rng.randrange(256) for _ in range(8)]
                    acc += sum(signed(w, 4) * signed(x, 8)
                               for w, x in zip(weights, activations))
                    assert -(1 << 23) <= acc < (1 << 23)
                    w = sum(n << (4 * j) for j, n in enumerate(weights))
                    x = sum(n << (8 * j) for j, n in enumerate(activations))
                    print(f"{w:08x}{x:016x}{acc & 0xffffff:06x}", file=out)


if __name__ == "__main__":
    vectors()
