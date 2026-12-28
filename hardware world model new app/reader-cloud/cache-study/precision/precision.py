"""Signed, block-scaled KV storage in a three-query online GQA replay."""
from pathlib import Path
import csv
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tile import Cache, D, KV, N, SEED, inputs, reference, tiled

# K and V use the same number of elements per scale but may differ in precision.
FORMATS = [(16, 16, 0), (8, 8, 64), (8, 8, 16), (4, 4, 64), (4, 4, 16), (8, 4, 64)]
TILE = 64
PRICE = .50  # assumed pJ/bit for either reads or writes at the rails
ETA = .90
ACCEPTED = 1 + .85 + .85**2


def encode(x, bits, group):
    """Quantize along the innermost axis. The earlier nibble goes in bits 3:0."""
    if bits not in (4, 8) or group <= 0 or group % 2 or x.shape[-1] % group:
        raise ValueError('choose 4 or 8 bits and an even group dividing the channel width')
    block = x.astype(np.float32).reshape(*x.shape[:-1], x.shape[-1] // group, group)
    peak = np.max(np.abs(block), axis=-1)
    limit = (1 << (bits - 1)) - 1
    # Round the scale to its *stored* value before encoding. Prevent underflow to zero.
    scale = np.maximum(peak / limit, np.float32(2**-24)).astype(np.float16)
    code = np.clip(np.rint(block / scale[..., None].astype(np.float32)),
                   -limit, limit).astype(np.int8)
    if bits == 4:
        u = code.view(np.uint8)
        code = (u[..., ::2] & 15) | (u[..., 1::2] << 4)
    return code, scale


def unpack(code, scale):
    if code.dtype == np.uint8:
        pair = np.empty((*code.shape[:-1], code.shape[-1] * 2), dtype=np.int8)
        pair[..., ::2] = (code << 4).view(np.int8) >> 4
        pair[..., 1::2] = code.view(np.int8) >> 4
        code = pair
    restored = code.astype(np.float32) * scale[..., None].astype(np.float32)
    return restored.reshape(*scale.shape[:-1], scale.shape[-1] * code.shape[-1])


class Packed:
    """Only loads of stored codes and scales cross the replay boundary."""

    def __init__(self, old, local, key_bits, value_bits, group):
        self.length = old.shape[2]
        self.old = []
        self.new = []
        self.read = self.written = 0
        for side, bits in enumerate((key_bits, value_bits)):
            self.old.append(encode(old[side], bits, group))
            self.new.append(encode(local[side], bits, group))
            self.written += sum(a.nbytes for a in self.new[-1])
        # Use the round-tripped appends locally too, avoiding a precision
        # change based on whether an entry belongs to the same causal block.
        self.local = np.stack([unpack(*pair) for pair in self.new])

    def load(self, head, left, right):
        assert 0 <= left < right <= self.length
        arrays = []
        for code, scale in self.old:
            sub = code[head, left:right], scale[head, left:right]
            self.read += sum(a.nbytes for a in sub)
            arrays.append(unpack(*sub))
        return arrays


def datum(model, length, stress):
    q, old, local = inputs(model, length, 'normal')
    if stress:
        # Paired stress: amplify two K channels per head. V and Q are unchanged.
        old[0, ..., ::64] *= 16
        local[0, ..., ::64] *= 16
    return q, old, local


def compare(actual, expected):
    # One row per query head and verification position.
    a = actual.astype(np.float64).reshape(-1, D)
    b = expected.astype(np.float64).reshape(-1, D)
    cosine = (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return dict(relative_L2=np.sqrt(np.sum((a - b)**2) / np.sum(b**2)),
                min_cosine=np.min(cosine), max_abs_error=np.max(np.abs(a - b)))


def traffic(model, length, cache):
    layers = {8: 32, 14: 48}[model]
    count = layers * KV * D * 2
    per = cache.written * 8 * layers // N
    total = (cache.read + cache.written) * 8 * layers
    assert total == per * (length + N)
    saved = (16 * count - per) * (length + N)
    return dict(prefix_layer_B=cache.read, append_layer_B=cache.written,
                Gbit_position=per / 1e9, Gbit_pass=total / 1e9,
                stored_bits_value=per / count,
                max_codec_pJ_value=PRICE * (16 - per / count),
                **{f'saved_input_mW_at_{rate}': saved * PRICE * rate / (1e9 * ACCEPTED * ETA)
                   for rate in (100, 150)})


def sweep():
    for model in (8, 14):
        for length, stress in ((129, False), (2048, False), (2048, True), (8192, False)):
            q, old, local = datum(model, length, stress)
            expected = reference(q, Cache(old, local), local)
            for kb, vb, group in FORMATS:
                if kb == 16:
                    mem = Cache(old, local)
                    active = local
                else:
                    mem = Packed(old, local, kb, vb, group)
                    active = mem.local
                actual = tiled(q, mem, active, TILE)
                assert np.isfinite(actual).all()
                yield dict(model_B=model, prefix=length, seed=SEED + model + length,
                           K_outliers=int(stress), K_bits=kb, V_bits=vb, group=group,
                           **compare(actual, expected), **traffic(model, length, mem))
                del mem


if __name__ == '__main__':
    records = list(sweep())
    with (HERE / 'precision.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
