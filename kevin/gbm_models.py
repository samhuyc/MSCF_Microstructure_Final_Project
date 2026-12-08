"""Person 4: per-stock LightGBM models matched to Person 3's sample, split and metrics.

Design (agreed before implementation):
- Same rows as Person 3 (`common_row`), same whole-date 10 / 4 / 4 split, same response in bp.
- One model per stock, like Person 3.
- Two nested feature sets: A = Person 3's 8 inputs, B = all allowed features except
  `symbol` (constant within a stock) and `weekday` (2 training dates per weekday).
- Hyperparameters chosen only with expanding whole-date folds inside the 10 training dates.
  Validation and test dates are never used for any choice.
- Final models are fitted once on the 10 training dates and frozen; test is scored once.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "flo"))
from traditional_models import load_panel, INPUTS  # noqa: E402  (Person 3's validated loader)

RESULTS = HERE / "results"
MODELS_DIR = HERE / "models"
SEED = 46982

# Never allowed: closing-quote columns that reveal the same-window target.
FORBIDDEN = {"bid", "ask", "mid", "bsize", "asize", "spread_bps", "depth_imbalance", "vwap",
             "notional", "buy_volume", "sell_volume", "unknown_volume", "unknown_count",
             "classified_fraction", "quote_age_seconds", "quote_ok", "target_bps",
             "label_timestamp", "quote_timestamp", "eligible", "split", "date", "timestamp"}

WITHIN_BAR = ["signed_volume", "net_last_1s", "net_decay_1s", "net_last_100ms", "volume",
              "trade_count", "trade_imb", "count_imb", "last_signed_size", "max_size",
              "size_hhi", "sign_repeat", "eff_spread_bps", "flow_per_depth", "relative_volume_1m"]
OPENING = ["open_bid_size", "open_ask_size", "open_spread_bps", "open_imb", "imb_change_5s",
           "wmid_gap_bps", "bid_refill_30s", "ask_refill_30s", "since_buy_s", "since_sell_s",
           "prior_quote_count", "prior_ofi_5s", "open_quote_age_s", "flow_prior_30s",
           "ret_10s_bps", "ret_1m_bps", "rv_1m_bps", "rv_5m_bps", "path_eff_1m",
           "range_pos_1m", "downside_share_1m"]
CLOCK = ["minutes_open"]
DROPPED = ["symbol", "weekday"]

FEATURE_SETS = {
    "A_person3_inputs": list(INPUTS),
    "B_all_allowed": WITHIN_BAR + OPENING + CLOCK,
}
SET_LABELS = {"A_person3_inputs": "GBM-A (Person 3 inputs)",
              "B_all_allowed": "GBM-B (all allowed)"}

BASE_PARAMS = dict(objective="regression", learning_rate=0.05, feature_fraction=0.8,
                   bagging_fraction=0.8, bagging_freq=1, seed=SEED, deterministic=True,
                   force_row_wise=True, num_threads=4, verbosity=-1)
GRID = [dict(num_leaves=nl, min_child_samples=mc, lambda_l2=l2)
        for nl in (15, 31, 63) for mc in (200, 1000) for l2 in (0.0, 10.0)]
MAX_ROUNDS = 2000
EARLY_STOP = 100
FIRST_VALIDATION_FOLD_DATE = 7  # folds: train on dates 1..k-1, evaluate on date k, k = 7..10


def check_feature_contract(allowed):
    """All model inputs must come from Sam's feature_columns.csv and never the forbidden set."""
    allowed = set(allowed)
    for name, cols in FEATURE_SETS.items():
        bad = set(cols) - allowed
        if bad:
            raise ValueError(f"{name} uses columns outside feature_columns.csv: {sorted(bad)}")
        if set(cols) & FORBIDDEN:
            raise ValueError(f"{name} uses a forbidden closing-quote column.")
    covered = set(WITHIN_BAR) | set(OPENING) | set(CLOCK) | set(DROPPED)
    if covered != allowed:
        raise ValueError(f"Feature groups do not partition the contract: {sorted(covered ^ allowed)}")


def load_rows():
    """Person 3's loader (timing checks + common_row), restricted to the common sample."""
    panel, audit, provenance = load_panel(ROOT)
    allowed = pd.read_csv(ROOT / "sam/part1_q_output/feature_columns.csv").feature.tolist()
    check_feature_contract(allowed)
    rows = panel.loc[panel.common_row].copy()
    return rows, audit, provenance


def date_folds(train_block):
    """Expanding whole-date folds inside the training dates only."""
    dates = np.sort(train_block.date.unique())
    if len(dates) != 10:
        raise ValueError("Expected the 10 training dates.")
    folds = []
    for k in range(FIRST_VALIDATION_FOLD_DATE, len(dates) + 1):
        fit_mask = train_block.date.isin(dates[:k - 1]).to_numpy()
        eval_mask = (train_block.date == dates[k - 1]).to_numpy()
        folds.append((fit_mask, eval_mask, str(pd.Timestamp(dates[k - 1]).date())))
    return folds


def _train(params, x, y, rounds, valid=None):
    data = lgb.Dataset(x, y, free_raw_data=False)
    kwargs = {}
    if valid is not None:
        kwargs = dict(valid_sets=[lgb.Dataset(valid[0], valid[1], reference=data)],
                      callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    return lgb.train({**BASE_PARAMS, **params}, data, num_boost_round=rounds, **kwargs)


def tune_stock(train_block, features):
    """Grid search on whole-date folds; returns per-candidate fold results."""
    x = train_block[features].to_numpy(dtype=float)
    y = train_block.target_bps.to_numpy(dtype=float)
    rows = []
    for gi, grid in enumerate(GRID):
        params = dict(grid)
        for fit_mask, eval_mask, eval_date in date_folds(train_block):
            booster = _train(params, x[fit_mask], y[fit_mask], MAX_ROUNDS,
                             valid=(x[eval_mask], y[eval_mask]))
            pred = booster.predict(x[eval_mask], num_iteration=booster.best_iteration)
            sse = float(np.sum((y[eval_mask] - pred) ** 2))
            rows.append(dict(grid_id=gi, **grid, eval_date=eval_date, eval_rows=int(eval_mask.sum()),
                             best_iteration=int(booster.best_iteration), sse=sse))
    return pd.DataFrame(rows)


def choose(fold_results):
    """Lowest pooled fold RMSE; rounds = mean best iteration scaled from 9 to 10 dates."""
    summary = fold_results.groupby("grid_id").agg(
        num_leaves=("num_leaves", "first"), min_child_samples=("min_child_samples", "first"),
        lambda_l2=("lambda_l2", "first"), sse=("sse", "sum"), rows=("eval_rows", "sum"),
        mean_best_iteration=("best_iteration", "mean"))
    summary["fold_rmse_bps"] = np.sqrt(summary.sse / summary.rows)
    best = summary.fold_rmse_bps.idxmin()
    pick = summary.loc[best]
    params = dict(num_leaves=int(pick.num_leaves), min_child_samples=int(pick.min_child_samples),
                  lambda_l2=float(pick.lambda_l2))
    rounds = max(1, int(round(pick.mean_best_iteration * 10 / 9)))
    return params, rounds, summary


def fit_final(train_block, features, params, rounds):
    return _train(dict(params), train_block[features].to_numpy(dtype=float),
                  train_block.target_bps.to_numpy(dtype=float), rounds)


def predict(booster, frame, features):
    return booster.predict(frame[features].to_numpy(dtype=float))


def score(frame, pred_cols, base_col="pred_train_mean", splits=("train", "validation")):
    """Person 3's metric definitions, extended to any prediction columns."""
    out = []
    for (split, symbol), block in frame[frame.split.isin(splits)].groupby(["split", "symbol"]):
        y = block.target_bps.to_numpy()
        base = block[base_col].to_numpy()
        for col in pred_cols:
            r = y - block[col].to_numpy()
            out.append(dict(split=split, symbol=symbol, model=col.removeprefix("pred_"),
                            rows=len(block), rmse_bps=np.sqrt(np.mean(r ** 2)),
                            mae_bps=np.mean(np.abs(r)),
                            r2_vs_split_mean=1 - np.sum(r ** 2) / np.sum((y - y.mean()) ** 2),
                            r2_vs_train_mean=1 - np.sum(r ** 2) / np.sum((y - base) ** 2),
                            bias_bps=np.mean(r)))
    return pd.DataFrame(out)


def load_params(path=None):
    return json.loads(Path(path or RESULTS / "gbm_params.json").read_text())
