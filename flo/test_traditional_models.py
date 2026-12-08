"""Focused checks for model math, serialization, and timing safeguards."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from traditional_models import (assert_splits, design, fit_models, load_bundle, load_panel, INPUTS,
                               predict_models, save_bundle)


def fixture():
    rng = np.random.default_rng(19)
    n = 180
    f = pd.DataFrame({"date": np.repeat(pd.date_range("2020-01-01", periods=6), n//6),
        "timestamp": pd.date_range("2020-01-01", periods=n, freq="5s"), "symbol": "AAPL",
        "split": "train", "signed_volume": rng.normal(0, 2000, n),
        "open_spread_bps": rng.uniform(.5, 3, n), "open_bid_size": rng.uniform(1, 20, n),
        "open_ask_size": rng.uniform(1, 20, n), "rv_1m_bps": rng.uniform(1, 10, n),
        "open_imb": rng.uniform(-1, 1, n), "ret_10s_bps": rng.normal(size=n),
        "minutes_open": rng.uniform(0, 390, n)})
    f["target_bps"] = 0.4 + .7*f.signed_volume/1000 + rng.normal(0, .1, n)
    return f


class ModelChecks(unittest.TestCase):
    def test_kyle_matches_closed_form(self):
        f = fixture()
        bundle, _ = fit_models(f)
        b = bundle["models"]["AAPL"]["coefficients"]["kyle"]
        q, y = f.signed_volume/1000, f.target_bps
        slope = np.sum((q-q.mean())*(y-y.mean()))/np.sum((q-q.mean())**2)
        self.assertAlmostEqual(b["q_1000"], slope, places=12)
        self.assertAlmostEqual(b["intercept"], y.mean()-slope*q.mean(), places=12)

    def test_dynamic_marginal_effect(self):
        f = fixture()
        bundle, _ = fit_models(f)
        before = predict_models(f, bundle)
        shifted = f.copy()
        shifted.signed_volume += 1000
        after = predict_models(shifted, bundle)
        np.testing.assert_allclose(after.pred_dynamic-before.pred_dynamic,
                                   before.dynamic_lambda_bps_per_1000, atol=1e-12)

    def test_json_and_target_independence(self):
        f = fixture()
        bundle, _ = fit_models(f)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"model.json"
            save_bundle(bundle, p)
            restored = load_bundle(p)
        pd.testing.assert_frame_equal(predict_models(f, bundle),
                                      predict_models(f.drop(columns="target_bps"), restored))

    def test_prediction_does_not_modify_fitted_state(self):
        import json
        f = fixture()
        bundle, _ = fit_models(f)
        frozen = json.dumps(bundle, sort_keys=True)
        shifted = f.copy()
        shifted.open_spread_bps *= 100
        predict_models(shifted, bundle)
        self.assertEqual(frozen, json.dumps(bundle, sort_keys=True))

    def test_split_overlap_and_reverse_order_rejected(self):
        f = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-03"]),
                          "split": ["train", "validation", "test"]})
        with self.assertRaises(ValueError):
            assert_splits(f)
        f.date = pd.to_datetime(["2020-01-02", "2020-01-01", "2020-01-03"])
        with self.assertRaises(ValueError):
            assert_splits(f)

    def test_design_uses_no_response_or_closing_quotes(self):
        f = fixture()
        bundle, _ = fit_models(f)
        state = bundle["models"]["AAPL"]["state"]
        before, names = design(f, "dynamic", state)
        f["target_bps"] = 1e9
        f["mid"] = 1e9
        f["spread_bps"] = 1e9
        after, _ = design(f, "dynamic", state)
        np.testing.assert_array_equal(before, after)
        self.assertEqual(len(names), 12)

    def test_loader_rejects_forward_label_convention(self):
        f = fixture()
        f['timestamp'] = f.date + pd.Timedelta(hours=9, minutes=30) + pd.to_timedelta(
            np.tile(np.arange(30)*5, 6), unit='s')
        f['split'] = np.repeat(['train', 'validation', 'test'], 60)
        f['mid'] = 100. + np.arange(len(f))*.01
        group = f.groupby(['symbol', 'date'])
        f['target_bps'] = 1e4*np.log(f.mid / group.mid.shift())
        f['eligible'] = f.target_bps.notna()
        f['label_timestamp'] = f.timestamp.where(f.eligible)
        for opening, closing in [('open_bid_size', 'bsize'), ('open_ask_size', 'asize'),
                                 ('open_spread_bps', 'spread_bps'), ('open_imb', 'depth_imbalance')]:
            f[closing] = f[opening]
            f[opening] = f.groupby(['symbol','date'])[closing].shift()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/'sam/part1_q_output'
            out.mkdir(parents=True)
            pd.DataFrame({'feature':INPUTS}).to_csv(out/'feature_columns.csv', index=False)
            path = out/'taq_5s_full_panel.csv.gz'
            f.to_csv(path, index=False)
            valid, _, _ = load_panel(Path(d))
            self.assertGreater(valid.common_row.sum(), 0)
            f['label_timestamp'] += pd.Timedelta(seconds=5)
            f.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'Forward labels detected'):
                load_panel(Path(d))


if __name__ == "__main__":
    unittest.main()
