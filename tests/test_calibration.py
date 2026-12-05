"""Tests for calibration: every metric against a hand-computable case."""

import unittest

import numpy as np

from evidex import calibration as cal


class TestEce(unittest.TestCase):
    def test_perfectly_confident_and_correct(self):
        P = np.array([[1.0, 0.0], [1.0, 0.0]])
        y = np.array([0, 0])
        self.assertAlmostEqual(cal.ece(P, y), 0.0, places=6)

    def test_confident_and_wrong(self):
        P = np.array([[1.0, 0.0], [1.0, 0.0]])
        y = np.array([1, 1])
        self.assertAlmostEqual(cal.ece(P, y), 1.0, places=6)

    def test_half_confident_half_right(self):
        P = np.array([[0.5, 0.5], [0.5, 0.5]])
        y = np.array([0, 1])
        self.assertAlmostEqual(cal.ece(P, y), 0.0, places=6)


class TestBrier(unittest.TestCase):
    def test_perfect(self):
        P = np.array([[1.0, 0.0], [0.0, 1.0]])
        y = np.array([0, 1])
        self.assertAlmostEqual(cal.brier(P, y, [0, 1]), 0.0, places=9)

    def test_coin_flip(self):
        P = np.array([[0.5, 0.5]])
        y = np.array([0])
        self.assertAlmostEqual(cal.brier(P, y, [0, 1]), 0.5, places=9)


class TestThresholdAtFpr(unittest.TestCase):
    def test_no_false_positive_allowed(self):
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
        positive = np.array([False, False, False, False, True])
        # floor(0.05 * 4) = 0 false positives -> threshold just above 0.4
        thr = cal.threshold_at_fpr(scores, positive, 0.05)
        self.assertGreater(thr, 0.4)
        self.assertLess(thr, 0.9)

    def test_quarter_allows_one(self):
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
        positive = np.array([False, False, False, False, True])
        # floor(0.25 * 4) = 1 false positive -> threshold just above 0.3
        thr = cal.threshold_at_fpr(scores, positive, 0.25)
        self.assertGreater(thr, 0.3)
        self.assertLess(thr, 0.4)

    def test_achieved_fpr_is_bounded(self):
        rng = np.random.default_rng(0)
        scores = rng.random(200)
        positive = np.zeros(200, dtype=bool)
        positive[:50] = True
        info = cal.precision_at_fpr(scores, positive, 0.05)
        self.assertLessEqual(info["achieved_fpr"], 0.05 + 1e-9)


class TestPlatt(unittest.TestCase):
    def test_monotone_in_logit(self):
        logits = np.array([[0.0], [1.0], [2.0], [3.0]])
        y = np.array([0, 0, 1, 1])
        scaler = cal.PlattScaler().fit(logits, y, [0])
        p = scaler.transform(logits)[:, 0]
        self.assertTrue(all(p[i] <= p[i + 1] + 1e-12 for i in range(len(p) - 1)))

    def test_rows_sum_to_one(self):
        logits = np.array([[1.0, 0.0], [0.0, 2.0]])
        y = np.array([0, 1])
        scaler = cal.PlattScaler().fit(logits, y, [0, 1])
        P = scaler.transform(logits)
        self.assertTrue(np.allclose(P.sum(axis=1), 1.0))
