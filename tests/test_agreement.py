"""Tests for Cohen's kappa on cases that can be computed by hand."""

import unittest

from evidex.agreement import cohen_kappa, disagreements, interpretation


class TestKappa(unittest.TestCase):
    def test_perfect_agreement(self):
        r = cohen_kappa(["A", "B", "A"], ["A", "B", "A"])
        self.assertEqual(r["po"], 1.0)
        self.assertEqual(r["kappa"], 1.0)

    def test_chance_level(self):
        # po = 0.5, pe = 0.5 -> kappa 0
        r = cohen_kappa(["A", "A", "B", "B"], ["A", "B", "A", "B"])
        self.assertAlmostEqual(r["po"], 0.5)
        self.assertAlmostEqual(r["pe"], 0.5)
        self.assertAlmostEqual(r["kappa"], 0.0, places=6)

    def test_hand_computed_case(self):
        # 4 items, agreement on 3: po = .75
        # counts: p1 A2 B1 C1 ; p2 A2 B2 -> pe = (2*2 + 1*2 + 1*0)/16 = 6/16 = .375
        # kappa = (.75 - .375)/(1 - .375) = .6
        r = cohen_kappa(["A", "A", "B", "C"], ["A", "A", "B", "B"])
        self.assertAlmostEqual(r["po"], 0.75)
        self.assertAlmostEqual(r["pe"], 0.375)
        self.assertAlmostEqual(r["kappa"], 0.6, places=6)

    def test_degenerate_single_label(self):
        r = cohen_kappa(["A", "A"], ["A", "A"])
        self.assertEqual(r["kappa"], 1.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            cohen_kappa(["A"], ["A", "B"])

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            cohen_kappa([], [])


class TestBands(unittest.TestCase):
    def test_bands(self):
        self.assertEqual(interpretation(0.85), "almost perfect")
        self.assertEqual(interpretation(0.65), "substantial")
        self.assertEqual(interpretation(0.45), "moderate")
        self.assertEqual(interpretation(0.25), "fair")
        self.assertEqual(interpretation(0.05), "slight")


class TestDisagreements(unittest.TestCase):
    def test_lists_only_differing_rows(self):
        rows = disagreements(["A", "B"], ["A", "C"], ["x", "y"])
        self.assertEqual(rows, [{"id": "y", "pass1": "B", "pass2": "C"}])
