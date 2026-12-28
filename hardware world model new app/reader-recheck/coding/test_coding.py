"""Bit-exact decoding, framing accounting and known trace counts."""
import csv
import unittest
import coding as c


class Checks(unittest.TestCase):
    def test_every_byte_and_tail(self):
        for n in [1, 7, 8, 9, 64, 256]:
            rows = [bytes((k + i*7) % 256 for i in range(8)) for k in range(n)]
            for code in c.CODES:
                encoded = c.transform(rows, code, False)
                for dbi in c.DBI:
                    for frame in c.FRAMES:
                        wire = c.encode(encoded, frame, dbi)
                        decoded = c.decode(wire, n, frame)
                        self.assertEqual(c.transform(decoded, code, False, True), rows)

    def test_sync_and_padding(self):
        rows = c.load("quantized")[:425]
        for frame, length in [("none", 3400), ("byte", 4250), ("burst64", 3456),
                              ("burst64_pad", 3640)]:
            bits = c.encode(c.transform(rows, "raw", False), frame, "off")
            self.assertEqual(len(bits), length)
            if frame.startswith("burst"):
                self.assertEqual(bits[:8], [255, 0, 255, 0, 0, 255, 0, 255])
                bits[0] ^= 1
                with self.assertRaises(ValueError):
                    c.decode(bits, 425, frame)

    def test_dbi_choices(self):
        word = [bytes([255, 15, 255, 255, 255, 255, 255, 255])]
        self.assertEqual(c.encode(word, "none", "gt4")[:2], [256, 15])
        self.assertEqual(c.encode(word, "none", "hold_tie")[:2], [256, 496])
        for method in c.DBI[1:]:
            levels = c.encode(c.transform(c.load("random"), "raw", False), "none", method)
            self.assertTrue(all(((a ^ b) & 255).bit_count() <= 4
                                for a, b in zip([0] + levels, levels)))

    def test_metadata(self):
        for kind in ["fp16", "random16"]:
            rows = c.trace(c.load("quantized"), 425, kind)
            wire = c.transform(rows, "gray_plane", True)
            self.assertEqual(wire[16::17], c.transform(rows[16::17], "raw", False))
            self.assertEqual(c.transform(wire, "gray_plane", True, True), rows)

    def test_fixed_counts_and_pacing(self):
        rows = c.load("quantized")[:425]
        for code, frame, dbi, counts in [
            ("raw", "byte", "off", (14379, 0)),
            ("raw", "none", "off", (9673, 0)),
            ("gray_plane", "none", "gt4", (6725, 529)),
        ]:
            bits = c.encode(c.transform(rows, code, False), frame, dbi)
            r = c.stats(bits, 425, dbi != "off")
            self.assertEqual((r["data_transitions"], r["flag_transitions"]), counts)
        with (c.HERE / "paced.csv").open() as f:
            paced = list(csv.DictReader(f))
        self.assertEqual(len(paced), 144)
        for r in paced:
            self.assertEqual((r["verified_bits"], r["UI"]), ("27200", "5120"))

    def test_csv(self):
        with (c.HERE / "toggles.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 576)
        for r in rows:
            count = int(r["flag_transitions"]) + int(r["data_transitions"])
            n = int(r["verified_bits"])
            self.assertEqual(n, int(r["bytes_per_lane"])*64)
            self.assertAlmostEqual(float(r["changes_per_bit"]), count / n)
            self.assertAlmostEqual(float(r["all_alpha_per_data_wire"]),
                                   count / (8 * (int(r["UI"])-1)))
            if r["dbi"] == "off":
                self.assertEqual(int(r["flag_transitions"]), 0)

    def test_decoder_report(self):
        with (c.HERE / "decoder.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 10)
        for r in rows:
            self.assertEqual(int(r["decoded_bits"]), 256*32*8)
            base = next(b for b in rows if b["traffic"] == r["traffic"]
                        and b["mode"] == r["output_layout"])
            diff = float(r["total_mW"]) - float(base["total_mW"])
            self.assertAlmostEqual(diff / 32, float(r["incremental_pJ_bit"]))
            self.assertAlmostEqual(float(r["total_mW"]), sum(float(r[k+"_mW"])
                                   for k in ("internal", "switching", "leakage")), places=6)

    def test_transients(self):
        import compare
        runs = compare.read("spice.csv")
        self.assertEqual(len(runs), 8)
        for r in runs:
            lane = int(r["lane"])
            payload = c.load("quantized")[:16]
            stream = c.encode(c.transform(payload, r["series"], False), "none", "off")
            count = sum((((a ^ b) >> lane) & 3).bit_count()
                        for a, b in zip(stream, stream[1:]+stream[:1]))
            self.assertEqual(count, int(r["transitions"]))
            self.assertAlmostEqual(sum(float(r[k+"_fJ"]) for k in
                ["tx_core", "tx_io", "rx_core", "rx_clk", "vref", "mux_core"]),
                float(r["total_fJ"]), places=5)
            passed = int(r["errors"]) == int(r["guard_errors"]) == 0 and float(r["pad_margin_mV"]) >= 25
            self.assertEqual(int(r["pass_screen"]), int(passed))
        for actual, saved in zip(compare.matched(), compare.read("compare.csv"), strict=True):
            for key in actual:
                if key == "first_lane" or actual[key] is None:
                    self.assertEqual(actual[key] or "", saved[key])
                else:
                    self.assertAlmostEqual(actual[key], float(saved[key]), places=6)
