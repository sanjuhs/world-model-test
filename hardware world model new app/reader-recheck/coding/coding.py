"""Reversible coding of the archived eight-lane byte stream. Python 3.10+."""
import csv
from pathlib import Path
import random
import struct

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "experiments/data/slice_payloads.csv"
CODES = ("raw", "gray", "plane", "gray_plane")
DBI = ("off", "gt4", "hold_tie")
FRAMES = ("none", "byte", "burst64", "burst64_pad")
SYNC = [255 if (0xa5 >> n) & 1 else 0 for n in range(8)]


def load(tag):
    with SOURCE.open() as f:
        rows = [r for r in csv.DictReader(f) if r["traffic"] == tag]
    assert len(rows) == 1024
    return [bytes(int(r[f"lane{k}"]) for k in range(8)) for r in rows]


def trace(raw, n, kind):
    if kind == "payload":
        return raw[:n]
    assert n % 17 == 0
    rng = random.Random(3017)
    result = []
    for group in range(n // 17):
        result.extend(raw[group*16:group*16+16])
        if kind == "fp16":
            result.append(struct.pack("<4e", *(2**rng.uniform(-8, -3) for _ in range(4))))
        else:
            result.append(bytes(rng.randrange(256) for _ in range(8)))
    return result


def indices(n, plane):
    if plane:
        return [(i, bit + side) for bit in (3, 2, 1, 0)
                for side in (0, 4) for i in range(n)]
    return [(i, b) for i in range(n) for b in range(8)]


def transform(rows, code, metadata, inverse=False):
    result = []
    start = 0
    while start < len(rows):
        scale = metadata and start % 17 == 16
        block = rows[start:start + (1 if scale else 8)]
        n = len(block)
        order = indices(n, "plane" in code and not scale)
        gray = "gray" in code and not scale
        if not inverse:
            flat = []
            for i, bit in order:
                word = 0
                for lane, byte in enumerate(block[i]):
                    if gray:
                        byte ^= (byte >> 1) & 0x77
                    word |= ((byte >> bit) & 1) << lane
                flat.append(word)
            result.extend(bytes(flat[i:i+8]) for i in range(0, len(flat), 8))
        else:
            buf = [bytearray(8) for _ in block]
            for (i, bit), word in zip(order, b"".join(block)):
                for lane in range(8):
                    buf[i][lane] |= ((word >> lane) & 1) << bit
            if gray:
                for row in buf:
                    for lane, byte in enumerate(row):
                        byte ^= (byte >> 1) & 0x77
                        row[lane] = byte ^ ((byte >> 2) & 0x33)
            result.extend(bytes(row) for row in buf)
        start += n
    return result


def schedule(n, frame):
    """Yield (row index or None, fixed symbols for non-payload intervals)."""
    if frame == "paced_byte":
        assert n == 425
        for slot in range(512):
            index = slot * 425 // 512
            if (slot+1)*425 // 512 == index:
                yield None, [0]*10
            else:
                yield None, [0, 255]
                yield index, None
        return
    if frame == "paced_burst":
        assert n == 425
        # 640 word positions, 7 sync words, 448 data/pad words, 185 idle.
        for j in range(7):
            gap = ((j+1)*185//7 - j*185//7)*8
            yield None, [0]*gap + SYNC
            for k in range(64):
                i = j*64 + k
                if i < n:
                    yield i, None
                else:
                    yield None, [0]*8
        return
    for i in range(n):
        if frame == "byte":
            yield None, [0, 255]
        if frame.startswith("burst") and i % 64 == 0:
            yield None, SYNC
        yield i, None
    if frame.endswith("_pad") and n % 64:
        yield None, [0]*(8*(64-n%64))


def encode(rows, frame, dbi):
    # First eight bits are data levels. Ninth bit is the optional flag.
    out = []
    prev = 0
    for index, fixed in schedule(len(rows), frame):
        if index is None:
            out.extend(fixed)
            prev = fixed[-1]
            continue
        for v in rows[index]:
            d = (v ^ (prev & 255)).bit_count()
            if dbi != "off" and (d > 4 or (d == 4 and dbi == "hold_tie" and prev & 256)):
                v ^= 511
            out.append(v)
            prev = v
    return out


def decode(bits, n, frame):
    out = []
    t = 0
    for index, fixed in schedule(n, frame):
        if index is None:
            if bits[t:t+len(fixed)] != fixed:
                raise ValueError("bad sync, header, or padding")
            t += len(fixed)
        else:
            out.append(bytes(v ^ 511 if v & 256 else v for v in bits[t:t+8]))
            t += 8
    if t != len(bits):
        raise ValueError("wrong stream length")
    return out


def stats(bits, n, sideband):
    changes = [a ^ b for a, b in zip(bits, bits[1:])]
    t = len(changes)
    data = sum((v & 255).bit_count() for v in changes)
    flags = sum(v >> 8 for v in changes)
    useful = n*64
    return dict(verified_bits=useful, UI=t+1, wires=8+int(sideband),
                overhead_pct=100*(1-n*8/(t+1)), data_transitions=data,
                flag_transitions=flags, data_alpha=data/(8*t), flag_alpha=flags/t,
                all_alpha_per_data_wire=(data+flags)/(8*t),
                changes_per_bit=(data+flags)/useful,
                periodic_changes_per_bit=(data+flags+(bits[-1]^bits[0]).bit_count())/useful,
                data_ones=sum((v & 255).bit_count() for v in bits)/(8*(t+1)))


def evaluate(paced=False):
    for traffic in ("random", "quantized"):
        src = load(traffic)
        for meta in ("payload", "fp16", "random16"):
            for n in (425, 1024 if meta == "payload" else 1020):
                if paced and n != 425:
                    continue
                original = trace(src, n, meta)
                for code in CODES:
                    words = transform(original, code, meta != "payload")
                    for frame in (("paced_byte", "paced_burst") if paced else FRAMES):
                        for dbi in DBI:
                            bits = encode(words, frame, dbi)
                            got = decode(bits, n, frame)
                            assert transform(got, code, meta != "payload", True) == original
                            yield dict(traffic=traffic, bytes_per_lane=n, metadata=meta,
                                       code=code, framing=frame, dbi=dbi,
                                       **stats(bits, n, dbi != "off"))


def save(paced):
    filename = "paced.csv" if paced else "toggles.csv"
    with (HERE/filename).open("w", newline="") as f:
        for i, row in enumerate(evaluate(paced)):
            if not i:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v
                             for k, v in row.items()})


if __name__ == "__main__":
    save(False)
    save(True)
