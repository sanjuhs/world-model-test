"""Numerical one-layer GQA check with explicit prefix loads and local appends."""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
D = 128
KV = 8
N = 3
SCALE = np.float32(D ** -.5)
SEED = 5581
TOL = 5e-5


class Cache:
    """Count FP16 array transfers at the requested KV interface boundary."""

    def __init__(self, old, local):
        self.length = old.shape[2]
        self.data = np.empty((2, KV, self.length + N, D), dtype=np.float16)
        self.data[:, :, :self.length] = old
        self.data[:, :, self.length:] = local
        self.written = local.nbytes
        self.read = self.loads = self.largest = 0

    def load(self, head, left, right):
        assert 0 <= left < right <= self.length
        tile = self.data[:, head, left:right]
        self.read += tile.nbytes
        self.loads += 1
        self.largest = max(self.largest, tile.nbytes)
        return tile.astype(np.float32)


def tiled(q, mem, local, size):
    """Per KV head, keep all three query positions and rescale online."""
    if size < 1:
        raise ValueError('a tile needs at least one position')
    result = np.empty(q.shape, dtype=np.float32)
    for head in range(KV):
        query = q[head].astype(np.float32)
        numer = np.zeros_like(query)
        denom = np.zeros(query.shape[:-1], dtype=np.float32)
        peak = np.full_like(denom, -np.inf)
        # Final iteration uses the local appends, never reading them back.
        for left in range(0, mem.length + size, size):
            if left < mem.length:
                k, v = mem.load(head, left, min(left + size, mem.length))
            else:
                k, v = local[:, head].astype(np.float32)
            score = np.einsum('ngd,td->ngt', query, k) * SCALE
            if left >= mem.length:
                score = np.where(np.tri(N, dtype=bool)[:, None, :], score, -np.inf)
            updated = np.maximum(peak, score.max(axis=-1))
            carry = np.exp(peak - updated)
            mass = np.exp(score - updated[..., None])
            denom = carry * denom + mass.sum(axis=-1)
            numer = carry[..., None] * numer + np.einsum('ngt,td->ngd', mass, v)
            peak = updated
        result[head] = numer / denom[..., None]
    return result


def reference(q, mem, local):
    """Separate causal queries, full-context softmax and no streaming state."""
    result = np.empty(q.shape, dtype=np.float32)
    for pos in range(N):
        for head in range(KV):
            visible = local[:, head, :pos + 1].astype(np.float32)
            if mem.length:
                old = mem.load(head, 0, mem.length)
                visible = np.concatenate((old, visible), axis=1)
            k, v = visible
            for i, query in enumerate(q[head, pos].astype(np.float32)):
                z = np.einsum('td,d->t', k, query) * SCALE
                weights = np.exp(z - np.max(z))
                weights /= np.sum(weights)
                result[head, pos, i] = np.sum(v * weights[:, None], axis=0)
    return result


def inputs(model, length, pattern):
    rng = np.random.default_rng(SEED + length + model)
    def sample(*shape):
        return rng.standard_normal(shape, dtype=np.float32).astype(np.float16)
    q = sample(KV, N, {8: 4, 14: 5}[model], D)
    old = sample(2, KV, length, D)
    local = sample(2, KV, N, D)
    if pattern == 'flat':
        q.fill(0)
    elif pattern == 'late_peak':
        # Scores near -181 in the prefix and +181 in the local tile.
        q.fill(4)
        old[0].fill(-4)
        local[0].fill(4)
    elif pattern == 'sharp':
        q *= 128
    elif pattern != 'normal':
        raise ValueError(pattern)
    return q, old, local


def sweep():
    settings = [(0, 64, 'normal'), (1, 64, 'normal'), (63, 64, 'flat'),
                (64, 64, 'normal'), (65, 64, 'late_peak'), (129, 32, 'sharp'),
                (2048, 64, 'normal'), (2051, 127, 'normal'), (8192, 128, 'normal')]
    for model in [8, 14]:
        for length, size, pattern in settings:
            q, old, local = inputs(model, length, pattern)
            baseline = Cache(old, local)
            expected = reference(q, baseline, local)
            del baseline.data
            shared = Cache(old, local)
            actual = tiled(q, shared, local, size)
            delta = actual - expected
            assert np.isfinite(delta).all() and np.max(np.abs(delta)) <= TOL
            yield dict(model_B=model, prefix=length, size=size, pattern=pattern,
                       seed=SEED + length + model, query_heads=q.shape[2] * KV,
                       output_values=actual.size, shared_loads=shared.loads,
                       max_tile_bytes=shared.largest, shared_read_B=shared.read,
                       reference_read_B=baseline.read, shared_write_B=shared.written,
                       reference_write_B=baseline.written,
                       max_abs_error=float(np.max(np.abs(delta))),
                       rms_error=float(np.sqrt(np.mean(delta.astype(np.float64)**2))))


if __name__ == '__main__':
    rows = list(sweep())
    with (HERE / 'tile.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
