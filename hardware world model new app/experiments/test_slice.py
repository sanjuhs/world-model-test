"""Physical and accounting checks for the coupled coupon model."""
import csv
import unittest

import numpy as np
from scipy.integrate import solve_ivp

import slice as sim


class CouponTests(unittest.TestCase):
    def test_payload_and_duty(self):
        for _, payload, framed in sim.traffic():
            self.assertEqual(payload.size, 65536)
            self.assertEqual(payload.size / framed.size, 0.8)
            decoded = framed.reshape(-1, 10, 8)[:, 2:, :].reshape(-1, 8)
            np.testing.assert_array_equal(decoded, payload)
        self.assertAlmostEqual(sim.TARGET_GBPS / (8 * sim.EFF), 0.78125)
        self.assertAlmostEqual(sim.BUDGET_MW / sim.TARGET_GBPS, 1.5625)

    def test_payload_archive(self):
        with (sim.ROOT / 'data' / 'slice_payloads.csv').open() as f:
            fields = list(csv.DictReader(f))
        for tag, payload, _ in sim.traffic():
            octets = np.array([[int(row[f'lane{i}']) for i in range(8)] for row in fields
                               if row['traffic'] == tag], dtype=np.uint8)
            decoded = np.unpackbits(octets[:, None, :], axis=1, bitorder='little')
            np.testing.assert_array_equal(payload, decoded.reshape(-1, 8))

    def test_critical_damping(self):
        # L=1000 pH, C=2.5 pF, R=2 sqrt(L/C) = 40 ohm, time constant 50 ps.
        ch = sim.Channel(40, 0, 1.0, 2.5, 0, .8)
        t = np.array([0, 25, 50, 250])
        y = sim.step(t, np.array([2.5]), ch)
        np.testing.assert_allclose(y[:, 0], 1 - (1 + t / 50) * np.exp(-t / 50))

    def test_settled_coupling_energy(self):
        ch = sim.fixtures()['C']
        response = sim.channel_response(ch, 0.25)
        aligned = np.tile((np.arange(128) % 2)[:, None], (1, 8))
        opposed = (aligned + np.arange(8)) % 2
        # E = 1/2 sum C (change in voltage)^2. Seven nearest-neighbor
        # capacitors each see 2V changes with opposite switching and 0V with aligned.
        for data, extra in [(aligned, 0), (opposed, 4 * 7 / 8 * ch.mutual_pF)]:
            row = sim.replay(data, data.size, ch, response)
            self.assertAlmostEqual(row['pJ_verified_bit'], 0.5 * ch.V**2 * (ch.C_pF + extra), 10)

    def test_independent_current_integration(self):
        # Independently solve in physical coordinates with voltage, current
        # and integrated source and resistor power as the state variables.
        ch = sim.fixtures()['C']
        inv_c = np.linalg.inv(ch.capacitance())
        resistance = ch.drive_ohm + ch.series_ohm
        rate = 2.5
        period = 1000 / rate
        trace = np.array([[0, 1, 0, 0, 1, 0, 1, 1], [1, 0, 1, 1, 0, 0, 1, 0]])
        y = np.zeros(18)
        for _ in range(7):
            y[-2:] = 0
            for bits in trace:
                u = bits * ch.V

                def rhs(t, state):
                    v, i = state[:8], state[8:16]
                    dv = np.einsum('ij,j->i', inv_c, i)
                    di = (u - v - resistance * i) / (ch.L_nH * 1000)
                    return np.r_[dv, di, np.sum(u * i), resistance * np.sum(i * i)]

                result = solve_ivp(rhs, [0, period], y, method='DOP853', atol=1e-13, rtol=1e-11)
                self.assertTrue(result.success)
                y = result.y[:, -1]
        self.assertAlmostEqual(y[-2], y[-1], places=9)
        tiled = np.tile(trace, (64, 1))
        row = sim.replay(tiled, tiled.size, ch, sim.channel_response(ch, rate))
        self.assertAlmostEqual(row['pJ_offered_bit'], y[-2] / trace.size, places=9)

    def test_exact_adversarial_pattern(self):
        # Build the history attaining the maximum zero voltage on one output.
        ch = sim.fixtures()['C']
        cap, q, taps, margins = response = sim.channel_response(ch, 2)
        h = np.einsum('jk,ik,lk->jil', taps[sim.CENTER], q, q)
        h[0, np.arange(8), np.arange(8)] = 0
        worst = np.argmax(np.maximum(h, 0).sum(axis=(0, 2)))
        data = (h[:, worst, :] > 0)[::-1]
        row = sim.replay(data, data.size, ch, response)
        self.assertAlmostEqual(row['trace_margin_mV'], margins[sim.CENTER] * ch.V * 1000, 8)
        self.assertGreater(margins[sim.CENTER], 0)
        self.assertLess(margins[40:61].min(), 0)

    def test_failed_delivery_is_not_credited(self):
        ch = sim.fixtures()['C']
        _, payload, framed = next(sim.traffic())
        result = sim.replay(framed, payload.size, ch, sim.channel_response(ch, 4))
        self.assertGreater(result['center_mismatches'], 0)
        self.assertIsNone(result['pJ_verified_bit'])

    def test_nominal_replay_and_archived_totals(self):
        with (sim.ROOT / 'data' / 'slice_pairs.csv').open() as f:
            pairs = list(csv.DictReader(f))
        self.assertEqual(len(pairs), 2 * len(sim.CASES) * len(sim.RATES))
        for traffic, payload, framed in sim.traffic():
            saved = next(p for p in pairs if p['case'] == 'nominal' and
                         p['traffic'] == traffic and p['raw_Gbps'] == '1')
            energy = {}
            for path, ch in sim.fixtures().items():
                data = payload if path == 'A' else framed
                response = sim.channel_response(ch, sim.EFF if path == 'A' else 1)
                self.assertGreater(response[-1][40:61].min(), 0)
                energy[path] = sim.replay(data, payload.size, ch, response)['pJ_verified_bit']
            for ref in ['A', 'B']:
                value = energy['C'] - energy[ref]
                self.assertAlmostEqual(value, float(saved[f'C_minus_{ref}_pJ_bit']), 9)
                self.assertAlmostEqual(5 * value, float(saved[f'C_minus_{ref}_target_mW']), 9)
                self.assertAlmostEqual(6.4 * value, float(saved[f'C_minus_{ref}_full_mW']), 9)

    def test_load_boundary(self):
        def guard(load):
            return sim.channel_response(sim.fixtures(contact_c=load)['C'], 1)[-1][40:61].min()

        self.assertGreater(guard(4.49), 0)
        self.assertLess(guard(4.51), 0)


if __name__ == '__main__':
    unittest.main()
