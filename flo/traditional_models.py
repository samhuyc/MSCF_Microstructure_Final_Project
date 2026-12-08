"""Person 3: same-window Kyle-style and state-dependent linear models.

No database credentials, network calls, pickle files, or test-set scoring.
Coefficients are estimated separately by stock on identical complete-case rows.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

SOURCE_COMMIT = "00f7f01213cae944990c28b4d70a6151249cb6b2"
INPUTS = ["signed_volume", "open_spread_bps", "open_bid_size", "open_ask_size",
          "rv_1m_bps", "open_imb", "ret_10s_bps", "minutes_open"]
STATES = ["log_spread", "log_depth", "log1p_rv"]
MODELS = ["train_mean", "kyle", "dynamic", "signed_log"]


def find_root(start=None):
    start = Path(start or Path.cwd()).resolve()
    for base in [start, *start.parents]:
        if (base / "sam/part1_q_output/feature_columns.csv").is_file():
            return base
    raise FileNotFoundError("Open the notebook from this repository; Sam's feature panel is required.")


def assert_splits(panel):
    if panel.groupby("date").split.nunique().ne(1).any():
        raise ValueError("A trading date spans multiple splits.")
    dates = {}
    for split in ["train", "validation", "test"]:
        part = panel.loc[panel.split.eq(split), "date"]
        if part.empty:
            raise ValueError(f"Missing split: {split}")
        dates[split] = (part.min(), part.max())
    if not (dates["train"][1] < dates["validation"][0]
            and dates["validation"][1] < dates["test"][0]):
        raise ValueError("Splits must be strictly chronological by whole trading date.")


def load_panel(root):
    """Validate timing on the full grid before filtering any modeling rows."""
    source = Path(root) / "sam/part1_q_output/taq_5s_full_panel.csv.gz"
    allowed = pd.read_csv(source.parent / "feature_columns.csv").feature.tolist()
    if not set(INPUTS).issubset(allowed):
        raise ValueError("Canonical feature contract is missing required opening/history inputs.")
    panel = pd.read_csv(source, parse_dates=["timestamp", "date", "label_timestamp"])
    panel = panel.sort_values(["symbol", "date", "timestamp"]).reset_index(drop=True)
    if panel.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("Duplicate stock/timestamp keys.")
    assert_splits(panel)
    group = panel.groupby(["symbol", "date"], sort=False)
    first = group.cumcount().eq(0)
    if not panel.timestamp.sub(group.timestamp.shift()).loc[~first].eq(pd.Timedelta(seconds=5)).all():
        raise ValueError("Full grid contains a gap; do not bridge missing intervals.")
    opening_mid = group.mid.shift()
    expected = 1e4 * np.log(panel.mid / opening_mid)
    eligible = panel.eligible
    if eligible.dtype != bool or not eligible.equals(panel.target_bps.notna()):
        raise ValueError("Eligibility mask is inconsistent.")
    if not panel.loc[eligible, "label_timestamp"].equals(panel.loc[eligible, "timestamp"]):
        raise ValueError("Forward labels detected: Person 3 requires Sam's same-window target.")
    if not np.allclose(panel.loc[eligible, "target_bps"], expected[eligible], rtol=1e-8, atol=1e-8):
        raise ValueError("Target disagrees with same-window midpoint return.")
    for opening, closing in [("open_bid_size", "bsize"), ("open_ask_size", "asize"),
                             ("open_spread_bps", "spread_bps"), ("open_imb", "depth_imbalance")]:
        if not np.allclose(panel[opening], group[closing].shift(), equal_nan=True):
            raise ValueError(f"Opening feature {opening} does not equal the previous boundary.")
    complete = np.isfinite(panel[INPUTS]).all(axis=1)
    complete &= panel.open_spread_bps.gt(0) & panel.open_bid_size.gt(0) & panel.open_ask_size.gt(0)
    complete &= panel.rv_1m_bps.ge(0)
    panel["common_row"] = eligible & complete
    audit = panel.groupby("split").agg(first_date=("date", "min"), last_date=("date", "max"),
        dates=("date", "nunique"), grid_rows=("timestamp", "size"),
        eligible_rows=("eligible", "sum"), common_rows=("common_row", "sum")).reindex(
            ["train", "validation", "test"])
    audit["common_pct_of_eligible"] = 100 * audit.common_rows / audit.eligible_rows
    provenance = {"source_commit": SOURCE_COMMIT, "input_path": str(source.relative_to(root)),
                  "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "target": "10000 * log(mid_end / mid_open)", "flow_unit": "1000 signed shares",
                  "test_outcomes_used_for_selection_or_scoring": False}
    return panel, audit, provenance


def raw_states(frame):
    return np.column_stack([np.log(frame.open_spread_bps),
                            np.log(frame.open_bid_size + frame.open_ask_size),
                            np.log1p(frame.rv_1m_bps)])


def fit_state(frame):
    raw = raw_states(frame)
    scale = raw.std(axis=0, ddof=0)
    if np.any(scale <= 0):
        raise ValueError("A state variable is constant in the fitting sample.")
    return {"mean": raw.mean(axis=0).tolist(), "scale": scale.tolist()}


def design(frame, model, state):
    q = frame.signed_volume.to_numpy(dtype=float) / 1000
    one = np.ones(len(frame))
    if model == "train_mean":
        return one[:, None], ["intercept"]
    if model == "kyle":
        return np.column_stack([one, q]), ["intercept", "q_1000"]
    if model == "signed_log":
        flow = np.sign(q) * np.log1p(np.abs(q))
        return np.column_stack([one, flow]), ["intercept", "signed_log_q"]
    if model != "dynamic":
        raise ValueError(f"Unknown model: {model}")
    z = (raw_states(frame) - np.asarray(state["mean"])) / np.asarray(state["scale"])
    clock = frame.minutes_open.to_numpy(dtype=float) / 390
    x = np.column_stack([one, q, z, frame.open_imb, frame.ret_10s_bps,
                         clock, clock**2, q[:, None] * z])
    names = ["intercept", "q_1000", *["z_" + k for k in STATES],
             "open_imb", "ret_10s_bps", "clock", "clock_squared", *["q_x_" + k for k in STATES]]
    return x, names


def ols_cluster(x, y, dates):
    """OLS via SVD; CR1 covariance clustered by trading date (few clusters)."""
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    n, k = x.shape
    if rank != k:
        raise ValueError("Rank-deficient design; inspect state controls.")
    residual = y - x @ beta
    labels = pd.factorize(dates)[0]
    count = len(np.unique(labels))
    if count < 2 or n <= k:
        raise ValueError("Cluster inference requires at least two dates and n > k.")
    scores = np.stack([x[labels == d].T @ residual[labels == d] for d in range(count)])
    # SVD avoids explicitly inverting X'X and its squared condition number.
    pinv = np.linalg.pinv(x)
    bread = pinv @ pinv.T
    correction = count / (count - 1) * (n - 1) / (n - k)
    covariance = correction * bread @ (scores.T @ scores) @ bread
    se = np.sqrt(np.maximum(np.diag(covariance), 0))
    return beta, se, count, float(np.linalg.cond(x))


def fit_models(frame):
    """Fit all specifications on the supplied historical rows (never split internally)."""
    if not np.isfinite(frame[INPUTS + ["target_bps"]]).all().all():
        raise ValueError("Fit requires common complete-case rows.")
    bundle = {"models": {}, "fit_first_date": str(frame.date.min().date()),
              "fit_last_date": str(frame.date.max().date()), "state_names": STATES,
              "inputs": INPUTS, "target": "same_window_bps"}
    rows = []
    for symbol, block in frame.groupby("symbol", sort=True):
        state = fit_state(block)
        per_stock = {"state": state, "coefficients": {}, "depth_cuts":
                     (block.open_bid_size + block.open_ask_size).quantile([1/3, 2/3]).tolist()}
        for model in MODELS:
            x, names = design(block, model, state)
            beta, se, clusters, condition = ols_cluster(x, block.target_bps.to_numpy(), block.date)
            per_stock["coefficients"][model] = dict(zip(names, beta.tolist()))
            critical = student_t.ppf(.975, df=clusters - 1)
            for name, value, error in zip(names, beta, se):
                rows.append(dict(symbol=symbol, model=model, term=name, estimate=value,
                    cluster_se=error, ci95_low=value-critical*error, ci95_high=value+critical*error,
                    date_clusters=clusters, fit_rows=len(block), design_condition=condition))
        bundle["models"][symbol] = per_stock
    return bundle, pd.DataFrame(rows)


def predict_models(frame, bundle):
    """Predict using features only; this also works when target_bps is absent."""
    out = frame[["date", "timestamp", "symbol", "split"]].copy()
    for model in MODELS:
        out["pred_" + model] = np.nan
    out["dynamic_lambda_bps_per_1000"] = np.nan
    out["depth_regime"] = ""
    for symbol, block in frame.groupby("symbol", sort=True):
        fit = bundle["models"][symbol]
        for model in MODELS:
            x, names = design(block, model, fit["state"])
            beta = np.array([fit["coefficients"][model][n] for n in names])
            out.loc[block.index, "pred_" + model] = x @ beta
        z = (raw_states(block) - fit["state"]["mean"]) / fit["state"]["scale"]
        b = fit["coefficients"]["dynamic"]
        out.loc[block.index, "dynamic_lambda_bps_per_1000"] = b["q_1000"] + z @ np.array(
            [b["q_x_" + k] for k in STATES])
        cut1, cut2 = fit["depth_cuts"]
        depth = block.open_bid_size + block.open_ask_size
        out.loc[block.index, "depth_regime"] = np.where(depth <= cut1, "thin",
                                                      np.where(depth <= cut2, "middle", "deep"))
    if not np.isfinite(out.filter(regex="^pred_|^dynamic_lambda")).all().all():
        raise ValueError("Invalid predictions or missing ticker coefficients.")
    return out


def metrics(frame, predictions):
    """Report train/validation only, with a matched sample and explicit bp units."""
    rows = []
    for (split, symbol), block in frame[frame.split.isin(["train", "validation"])].groupby(["split", "symbol"]):
        y = block.target_bps.to_numpy()
        base = predictions.loc[block.index, "pred_train_mean"].to_numpy()
        for model in MODELS:
            residual = y - predictions.loc[block.index, "pred_" + model].to_numpy()
            rows.append(dict(split=split, symbol=symbol, model=model, rows=len(block),
                rmse_bps=np.sqrt(np.mean(residual**2)), mae_bps=np.mean(np.abs(residual)),
                r2_vs_split_mean=1-np.sum(residual**2)/np.sum((y-y.mean())**2),
                r2_vs_train_mean=1-np.sum(residual**2)/np.sum((y-base)**2), bias_bps=np.mean(residual)))
    return pd.DataFrame(rows)


def save_bundle(bundle, path):
    Path(path).write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\n")


def load_bundle(path):
    return json.loads(Path(path).read_text())
