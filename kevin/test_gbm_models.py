"""Focused checks for Person 4's design rules (run: python -m unittest discover -s kevin -v)."""
import unittest

import numpy as np
import pandas as pd

import gbm_models as g


class FeatureContract(unittest.TestCase):
    def test_sets_partition_sams_contract(self):
        allowed = pd.read_csv(g.ROOT / "sam/part1_q_output/feature_columns.csv").feature
        g.check_feature_contract(allowed)  # raises on any mismatch

    def test_no_forbidden_column_in_any_set(self):
        for cols in g.FEATURE_SETS.values():
            self.assertFalse(set(cols) & g.FORBIDDEN)
        self.assertEqual(set(g.FEATURE_SETS), {"A_person3_inputs", "B_all_allowed"})

    def test_person3_inputs_are_set_a(self):
        from traditional_models import INPUTS
        self.assertEqual(g.FEATURE_SETS["A_person3_inputs"], list(INPUTS))


class DateFolds(unittest.TestCase):
    def test_folds_expand_and_never_look_forward(self):
        dates = pd.bdate_range("2020-02-03", periods=10)
        block = pd.DataFrame({"date": np.repeat(dates, 3)})
        folds = g.date_folds(block)
        self.assertEqual(len(folds), 4)
        for k, (fit_mask, eval_mask, eval_date) in enumerate(folds, start=7):
            self.assertEqual(block.date[eval_mask].nunique(), 1)
            self.assertLess(block.date[fit_mask].max(), block.date[eval_mask].min())
            self.assertEqual(block.date[fit_mask].nunique(), k - 1)
            self.assertFalse((fit_mask & eval_mask).any())


class Metrics(unittest.TestCase):
    def test_score_matches_person3_definitions(self):
        frame = pd.DataFrame({"split": "validation", "symbol": "X",
                              "target_bps": [1.0, -1.0, 2.0, 0.0],
                              "pred_train_mean": [0.1] * 4, "pred_m": [0.5, -0.5, 1.5, 0.0]})
        row = g.score(frame, ["pred_m"]).iloc[0]
        r = frame.target_bps - frame.pred_m
        self.assertAlmostEqual(row.rmse_bps, np.sqrt(np.mean(r ** 2)))
        self.assertAlmostEqual(row.bias_bps, r.mean())
        self.assertAlmostEqual(row.r2_vs_train_mean,
                               1 - np.sum(r ** 2) / np.sum((frame.target_bps - 0.1) ** 2))


if __name__ == "__main__":
    unittest.main()
