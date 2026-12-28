"""Analytic timing checks independent of the simulator's scheduling recurrence."""
from dataclasses import replace
import unittest

import numpy as np

from decode import Setup, pipeline, simulate


def fixture(read=1, wire=1, compute=1, **options):
    """Give a 2,000-parameter tile the specified stage durations in µs."""
    # 1,000 B / (1 GB/s) = 1 µs. The full bank runs at 1,024 GB/s.
    return Setup(tile_params=2000, metadata=0, bank_MHz=62.5,
                 bank_eff=1 / (1024 * read), lanes=1, raw_Gbps=8 / wire,
                 framing=1, core_GMACs=2 / compute, core_eff=1,
                 stall_prob=0, **options)


class TestPipeline(unittest.TestCase):
    def test_uniform_storage(self):
        for r, w, c in [(3, 2, 1), (1, 3, 2), (2, 1, 3)]:
            # With one slot on each side of the wire, the next read can
            # overlap compute, but each wire transfer blocks both neighbors.
            for buffers, interval in [(1, w + max(r, c)), (2, max(r, w, c))]:
                with self.subTest(stages=(r, w, c), buffers=buffers):
                    s = fixture(r, w, c, buffers=buffers)
                    t, _, n = pipeline(s, 14000, (2, 3), np.random.default_rng(1))
                    self.assertEqual(n, 7)
                    np.testing.assert_allclose(t, r + w + c + 6 * interval)

    def test_uniform_near(self):
        # Vector flights are added once per group outside the tile pipeline.
        for buffers, interval in [(1, 5), (2, 3)]:
            s = fixture(2, 100, 3, arch="near", buffers=buffers)
            t, _, _ = pipeline(s, 10000, 2, np.random.default_rng(2))
            np.testing.assert_allclose(t, 5 + 4 * interval)

    def test_short_last_tile_receiver_limited(self):
        # The receiver sets 2 µs per full tile despite a 1 µs wire.
        # Wire ends at 3, 5, 6.5 µs. Final 1,500 parameters add 0.75 µs.
        s = fixture(receiver_GBs=0.5)
        t, _, n = pipeline(s, 5500, 1, np.random.default_rng(3))
        self.assertEqual(n, 3)
        np.testing.assert_allclose(t, 7.25)

    def test_exposed_and_hidden_stalls(self):
        class Traces:
            # Trial 0 has no stall. Delay the first and second tiles in
            # trials 1 and 2, respectively, by exactly 2 µs each.
            rows = iter([[1, 0, 1], [1, 1, 0], [1, 1, 1]])

            def random(self, batch):
                return np.array(next(self.rows))

        s = replace(fixture(compute=3), stall_prob=0.5, stall_us=2)
        t, stalls, _ = pipeline(s, 6000, 3, Traces())
        np.testing.assert_allclose(stalls, [0, 2, 2])
        # The second transfer still finishes by the end of the first MAC tile.
        np.testing.assert_allclose(t, [11, 13, 11])

    def test_serial_groups_full_token(self):
        # Force a single tile per group. All dense stage times now add.
        for arch, payload in [("storage", 531_250_000), ("near", 425_984)]:
            s = Setup(model_B=1, arch=arch, tile_params=100_000_000,
                      stall_prob=1, stall_us=4, barrier_us=2)
            result, times = simulate(s, trials=3)
            dense = 531_250_000 / 665.6e9 + 1e9 / 179.2e9 + payload / 51.2e9
            attention = max(67_141_632 / 32e9, 134_217_728 / 179.2e9)
            flights = 1 if arch == "storage" else 2
            seconds = dense + attention + 48 * (2 + 4 * flights) * 1e-6
            self.assertEqual(result["tiles"], 48)
            np.testing.assert_allclose(times, seconds * 1000, rtol=1e-11)
            self.assertAlmostEqual(result["sustained_tps"], 1 / seconds)
