"""Synthetic checks for the two number readouts."""

import json
import unittest

import numpy as np

from positive_lab.number_readout import score


class NumberReadoutTest(unittest.TestCase):
    def test_orientation_and_distances(self):
        ref = np.array([[[0, 3], [4, 0]], [[2, 3], [6, 0]]])
        query = np.array([[[1, 3], [5, 0]]])
        result = score(ref, query)
        json.dumps(result, allow_nan=False)
        single, centroid = result["single"], result["centroid"]
        self.assertEqual((single["feature"], single["threshold"], single["sign"]),
                         (0, 3.0, -1))
        self.assertEqual(single["margins"], [[2.0, -2.0]])
        self.assertEqual(centroid["margins"], [[5.0, -5.0]])
        for row in result.values():
            self.assertEqual(row["hits"], 1)
            self.assertEqual(row["choice"], 1.0)
            self.assertEqual(row["reference_pair"], 1.0)
        reversed_forms = score(ref[:, ::-1], query[:, ::-1])
        self.assertEqual(reversed_forms["single"]["sign"], 1)
        for rule in result:
            self.assertEqual(reversed_forms[rule]["pair"], 1.0)
            self.assertEqual(score(ref, query[:, ::-1])[rule]["choice"], 0.0)

    def test_pairs_outweigh_individual_decisions(self):
        first = [[4, 0], [4, 4], [0, 0], [4, 4]]  # 1 pair, 5 decisions
        second = [[6, 0], [6, 0], [0, 4], [0, 4]]  # 2 pairs, 4 decisions
        ref = np.stack([first, second], axis=2)
        row = score(ref, [[[3, 0], [1, 5]]])["single"]
        self.assertEqual(row["feature"], 1)
        self.assertEqual(row["reference_pair"], 0.5)
        self.assertEqual(row["reference_choice"], 0.5)
        self.assertEqual(row["pair"], 0.0)

    def test_decisions_then_lowest_index_break_pair_ties(self):
        first = [[6, 0], [0, 4], [4, 4]]  # 1 pair, 3 decisions
        second = [[4, 0], [4, 4], [0, 0]]  # 1 pair, 4 decisions
        ref = np.stack([first, second, second], axis=2)
        query = [[[6, 1, 4], [0, 2, 0]], [[6, 4, 4], [0, 0, 0]]]
        row = score(ref, query)["single"]
        self.assertEqual(row["feature"], 1)
        self.assertEqual(row["choice"], 0.5)
        self.assertEqual(row["hits"], 1)
        self.assertEqual(row["pair"], 0.5)
        self.assertEqual(row["reference_choice"], 4 / 6)

    def test_ties_fail_both_classes(self):
        for row in score([[[4], [0]]], [[[2], [0]], [[4], [2]]]).values():
            self.assertEqual(row["choice"], 0.5)
            self.assertEqual(row["hits"], 0)
        same_means = score([[[2], [0]], [[0], [2]]], [[[5], [0]]])
        self.assertEqual(same_means["single"]["sign"], 0)
        for row in same_means.values():
            self.assertEqual(row["choice"], 0)
            self.assertEqual(row["reference_pair"], 0)

    def test_centroid_uses_all_coordinates(self):
        ref = [[[1, 10], [0, 0]]]
        result = score(ref, [[[0, 9], [1, 1]]])
        self.assertEqual(result["single"]["pair"], 0)
        self.assertEqual(result["centroid"]["pair"], 1)

    def test_reject_bad_inputs(self):
        valid = np.ones((1, 2, 1))
        for bad in ([], np.zeros((0, 2, 1)), np.zeros((2, 2, 0)),
                    np.zeros((2, 1, 1)), np.ones((1, 2, 3)), valid * np.inf,
                    valid * np.nan, valid.astype(complex), valid.astype(str)):
            with self.assertRaises(ValueError):
                score(valid, bad)
            with self.assertRaises(ValueError):
                score(bad, valid)


if __name__ == "__main__":
    unittest.main()
