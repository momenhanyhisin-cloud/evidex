"""Tests for the fold assignment and the metrics.

`grouped_kfold` exists because the random protocol was suspect. The test that
matters is `test_no_group_crosses_the_split`: if it ever fails, the headline
number is fiction.
"""

import unittest

import numpy as np

from evidex import cv


Y = np.array([0] * 8 + [1] * 4 + [2] * 2 + [3] * 2)
GROUPS = ["d1", "d1", "d2", "d2", "d3", "d3", "d4", "d4",
          "d5", "d5", "d6", "d6",
          "d7", "d7",
          "d8", "d8"]


class TestStratified(unittest.TestCase):
    def test_covers_every_index_once(self):
        seen = []
        for _, test_idx in cv.stratified_kfold(Y, 4, seed=1):
            seen.extend(test_idx.tolist())
        self.assertEqual(sorted(seen), list(range(len(Y))))

    def test_deterministic(self):
        a = [t.tolist() for _, t in cv.stratified_kfold(Y, 4, seed=1)]
        b = [t.tolist() for _, t in cv.stratified_kfold(Y, 4, seed=1)]
        self.assertEqual(a, b)

    def test_rare_class_spread_over_folds(self):
        folds = [t for _, t in cv.stratified_kfold(Y, 2, seed=2)]
        for label in (2, 3):
            hits = sum(1 for t in folds if any(Y[i] == label for i in t))
            self.assertEqual(hits, 2, f"label {label} not spread")


class TestGrouped(unittest.TestCase):
    def test_no_group_crosses_the_split(self):
        for train, test in cv.grouped_kfold(Y, GROUPS, 4, seed=3):
            self.assertEqual(cv.leaked_groups(train, test, GROUPS), 0)

    def test_covers_every_index_once(self):
        seen = []
        for _, test in cv.grouped_kfold(Y, GROUPS, 4, seed=3):
            seen.extend(test.tolist())
        self.assertEqual(sorted(seen), list(range(len(Y))))

    def test_all_members_of_a_group_share_a_fold(self):
        for _, test in cv.grouped_kfold(Y, GROUPS, 4, seed=3):
            docs_in_test = {GROUPS[i] for i in test}
            for doc in docs_in_test:
                holders = [i for i, g in enumerate(GROUPS) if g == doc]
                self.assertTrue(all(i in set(test.tolist()) for i in holders))

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            list(cv.grouped_kfold(Y, GROUPS[:-1], 3))

    def test_deterministic(self):
        a = [t.tolist() for _, t in cv.grouped_kfold(Y, GROUPS, 4, seed=3)]
        b = [t.tolist() for _, t in cv.grouped_kfold(Y, GROUPS, 4, seed=3)]
        self.assertEqual(a, b)

    def test_overlapping_groups_are_detected(self):
        # the same group on both sides must be reported, not silently allowed
        self.assertEqual(cv.leaked_groups([0, 1], [1, 2], GROUPS), 1)


class TestMetrics(unittest.TestCase):
    def test_confusion_matrix_orientation(self):
        cm = cv.confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1], [0, 1])
        self.assertEqual(cm.tolist(), [[1, 1], [0, 2]])   # rows true, cols predicted

    def test_per_class_hand_values(self):
        cm = cv.confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1], [0, 1])
        prf = cv.per_class_prf(cm, [0, 1])
        self.assertAlmostEqual(prf[0]["precision"], 1.0)
        self.assertAlmostEqual(prf[0]["recall"], 0.5)
        self.assertAlmostEqual(prf[0]["f1"], round(2 * 1.0 * 0.5 / 1.5, 6))
        self.assertAlmostEqual(prf[1]["precision"], round(2 / 3, 6))
        self.assertAlmostEqual(prf[1]["recall"], 1.0)

    def test_perfect_prediction(self):
        self.assertEqual(cv.macro_f1([0, 1, 2], [0, 1, 2], [0, 1, 2]), 1.0)

    def test_zero_division_is_zero_not_nan(self):
        prf = cv.per_class_prf(cv.confusion_matrix([0], [0], [0, 1]), [0, 1])
        self.assertEqual(prf[1]["precision"], 0.0)
        self.assertEqual(prf[1]["f1"], 0.0)

    def test_majority_baseline_on_imbalanced_labels(self):
        y = [0, 0, 0, 1]
        base = cv.majority_baseline(y, [0, 1])
        self.assertEqual(base["accuracy"], 0.75)
        self.assertEqual(base["per_class"][1]["f1"], 0.0)

    def test_summarize_shapes(self):
        s = cv.summarize([0, 1], [0, 0], [0, 1])
        self.assertEqual(s["n"], 2)
        self.assertEqual(s["labels"], [0, 1])
        self.assertEqual(np.asarray(s["confusion"]).shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
