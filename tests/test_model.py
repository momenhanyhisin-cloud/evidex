"""Tests for the hand-written logistic regression.

The gradient check is the point of this file. If the analytic gradient is wrong,
every number in results/w3_report.md is wrong, and no amount of cross-validation
fixes that.
"""

import unittest

import numpy as np

from evidex.model import (OvRLogistic, StandardScaler, binary_gradients, binary_loss,
                          fit_logistic, sigmoid)


class TestSigmoid(unittest.TestCase):
    def test_extremes_do_not_overflow(self):
        # clipping at +-60 leaves 1e-26, not a NaN or an inf
        lo, hi = sigmoid(np.array([-1e4, 1e4]))
        self.assertLess(float(lo), 1e-20)
        self.assertAlmostEqual(float(hi), 1.0)
        self.assertFalse(np.isnan(lo) or np.isnan(hi))

    def test_midpoint(self):
        self.assertAlmostEqual(float(sigmoid(np.array([0.0]))[0]), 0.5)


class TestGradients(unittest.TestCase):
    def test_matches_numeric_gradient(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(20, 4))
        y = (rng.random(20) > 0.5).astype(float)
        w = rng.normal(size=4) * 0.3
        b = 0.2
        sw = rng.random(20) + 0.5
        gw, gb = binary_gradients(X, y, w, b, lam=0.1, sample_weight=sw)

        eps = 1e-6
        num_w = np.zeros_like(w)
        for i in range(len(w)):
            wp = w.copy(); wp[i] += eps
            wm = w.copy(); wm[i] -= eps
            num_w[i] = (binary_loss(X, y, wp, b, lam=0.1, sample_weight=sw)
                        - binary_loss(X, y, wm, b, lam=0.1, sample_weight=sw)) / (2 * eps)
        num_b = (binary_loss(X, y, w, b + eps, lam=0.1, sample_weight=sw)
                 - binary_loss(X, y, w, b - eps, lam=0.1, sample_weight=sw)) / (2 * eps)

        scale = max(1.0, float(np.max(np.abs(num_w))))
        self.assertLess(float(np.max(np.abs(gw - num_w))) / scale, 1e-6)
        self.assertLess(abs(gb - num_b) / scale, 1e-6)


class TestFit(unittest.TestCase):
    def test_separable_toy(self):
        X = np.array([[0.0], [0.1], [3.0], [3.2]])
        y = np.array([0.0, 0.0, 1.0, 1.0])
        w, b, _ = fit_logistic(X, y, lam=0.0, lr=0.5, epochs=4000)
        pred = (sigmoid(X @ w + b) > 0.5).astype(int)
        self.assertEqual(pred.tolist(), [0, 0, 1, 1])

    def test_regularisation_shrinks_weights(self):
        X = np.array([[0.0], [0.1], [3.0], [3.2]])
        y = np.array([0.0, 0.0, 1.0, 1.0])
        w_lo, _, _ = fit_logistic(X, y, lam=0.0, lr=0.1, epochs=2000)
        w_hi, _, _ = fit_logistic(X, y, lam=5.0, lr=0.1, epochs=2000)
        self.assertLess(abs(float(w_hi[0])), abs(float(w_lo[0])))


class TestScaler(unittest.TestCase):
    def test_round_trip(self):
        X = np.array([[1.0, 2.0], [3.0, 6.0]])
        Z = StandardScaler().fit_transform(X)
        self.assertAlmostEqual(float(Z[:, 0].mean()), 0.0)
        self.assertAlmostEqual(float(Z[:, 0].std()), 1.0)

    def test_constant_column_is_not_divided_by_zero(self):
        X = np.array([[5.0], [5.0]])
        Z = StandardScaler().fit_transform(X)
        self.assertTrue(np.all(Z == 0.0))

    def test_unfitted_transform_raises(self):
        with self.assertRaises(RuntimeError):
            StandardScaler().transform(np.zeros((2, 2)))


class TestOvR(unittest.TestCase):
    def test_three_blobs(self):
        # three blobs, each linearly separable from the other two; a 1-D layout
        # cannot do this because one class has to sit between the others
        X = np.array([[0.0, 0.0], [0.3, 0.1], [10.0, 0.0], [10.2, 0.2],
                      [0.0, 10.0], [0.1, 10.3]])
        y = np.array([0, 0, 1, 1, 2, 2])
        model = OvRLogistic(lam=0.01, lr=0.1, epochs=5000).fit(X, y)
        self.assertEqual(model.predict(X).tolist(), [0, 0, 1, 1, 2, 2])
        self.assertEqual(model.classes_, [0, 1, 2])

    def test_proba_rows_sum_to_one(self):
        X = np.array([[0.0], [5.0], [10.0]])
        y = np.array([0, 1, 2])
        P = OvRLogistic(lam=0.0, epochs=1000).fit(X, y).predict_proba(X)
        self.assertTrue(np.allclose(P.sum(axis=1), 1.0))

    def test_predict_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            OvRLogistic().predict(np.zeros((1, 2)))


if __name__ == "__main__":
    unittest.main()
