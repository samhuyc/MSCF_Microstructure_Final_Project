"""Offline hyperparameter search for Person 4 (run once; the notebook only reads the result).

Uses training dates only: expanding whole-date folds (fit on dates 1..k-1, evaluate on date k,
k = 7..10). Validation and test rows are dropped before anything else happens.

    python kevin/tune_gbm.py
"""
import json
import time

import pandas as pd

from gbm_models import (FEATURE_SETS, GRID, MAX_ROUNDS, EARLY_STOP, BASE_PARAMS, RESULTS,
                        load_rows, tune_stock, choose)


def main():
    started = time.perf_counter()
    rows, _, provenance = load_rows()
    train = rows.loc[rows.split.eq("train")].copy()
    del rows  # validation and test rows never reach the search
    RESULTS.mkdir(exist_ok=True)
    chosen, tables = {}, []
    for variant, features in FEATURE_SETS.items():
        chosen[variant] = {}
        for symbol, block in train.groupby("symbol", sort=True):
            t0 = time.perf_counter()
            folds = tune_stock(block, features)
            params, rounds, summary = choose(folds)
            chosen[variant][symbol] = dict(feature_set=variant, features=features, params=params,
                                           num_boost_round=rounds,
                                           fold_rmse_bps=float(summary.fold_rmse_bps.min()))
            summary = summary.reset_index().assign(variant=variant, symbol=symbol)
            tables.append(summary)
            print(f"{variant:24s} {symbol}: {params} rounds={rounds} "
                  f"fold RMSE={summary.fold_rmse_bps.min():.4f} ({time.perf_counter()-t0:.0f}s)",
                  flush=True)
    pd.concat(tables).to_csv(RESULTS / "tuning_folds.csv", index=False)
    meta = dict(protocol="expanding whole-date folds inside the 10 training dates; "
                         "evaluate dates 7, 8, 9, 10; pooled fold RMSE; "
                         "rounds = mean best iteration x 10/9",
                grid=GRID, base_params=BASE_PARAMS, max_rounds=MAX_ROUNDS,
                early_stopping_rounds=EARLY_STOP, input_sha256=provenance["input_sha256"],
                validation_or_test_used=False,
                tuning_seconds=round(time.perf_counter() - started, 1))
    (RESULTS / "gbm_params.json").write_text(json.dumps({"meta": meta, "models": chosen},
                                                        indent=2) + "\n")
    print(f"done in {meta['tuning_seconds']}s")


if __name__ == "__main__":
    main()
