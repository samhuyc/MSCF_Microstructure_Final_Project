# Person 4: gradient boosting, model comparison and look-ahead audit

This builds on Yujie's TAQ engineering, Sam's q feature panel and Florence's (Person 3's) linear models. It does not change their files.

## Start here

- [Part4_Gradient_Boosting.ipynb](Part4_Gradient_Boosting.ipynb): the executed notebook, with equations, frozen LightGBM fits, the comparison against Person 3, SHAP importance, flow-response curves, the look-ahead audit and the single test scoring.
- [Part4_Gradient_Boosting.html](Part4_Gradient_Boosting.html): the same notebook as HTML.
- [gbm_models.py](gbm_models.py): feature sets, whole-date folds, fitting and metrics.
- [tune_gbm.py](tune_gbm.py): the offline hyperparameter search, which uses training dates only.
- [test_gbm_models.py](test_gbm_models.py): checks on the feature contract, the folds and the metrics.

## Run

From the repository root:

```bash
python -m pip install -r kevin/requirements.txt
python -m unittest discover -s kevin -v
python kevin/tune_gbm.py            # optional: rewrites kevin/results/gbm_params.json
jupyter nbconvert --to notebook --execute --inplace kevin/Part4_Gradient_Boosting.ipynb
jupyter nbconvert --to html kevin/Part4_Gradient_Boosting.ipynb
```

The notebook reads the saved hyperparameters and refits the final models in seconds. The search itself runs offline, which keeps the combined team notebook inside the 15-minute limit. Each fitted model is also saved in ONNX format in `kevin/models/`, and the notebook checks that the ONNX predictions match LightGBM.

## Design: matched to Person 3

| Item | Setting |
|---|---|
| Rows | Person 3's `common_row` sample: 139,721 train, 55,892 validation and 55,906 test rows |
| Split | Whole dates, 10 / 4 / 4, unchanged |
| Response | Same-window midpoint return in bp |
| Structure | One model per stock |
| Metrics | Person 3's definitions: RMSE, MAE, $R^2$ against the split mean, $R^2$ against the training mean, and bias |
| Tuning | A 12-point grid scored on expanding whole-date folds inside the training dates (evaluated on dates 7–10). Validation and test dates are never used for any choice. |
| Test | Frozen training-only fits for every model, scored once |

Feature sets:

- **GBM-A:** Person 3's 8 inputs.
- **GBM-B:** all 37 allowed features. `symbol` and `weekday` are dropped.

## Main results (RMSE in bp, same rows for every model)

| Stock | Kyle (val) | Dynamic (val) | GBM-A (val) | GBM-B (val) | Kyle (test) | Dynamic (test) | GBM-A (test) | GBM-B (test) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AAPL | 2.113 | 2.099 | 2.089 | **2.009** | 5.623 | 5.608 | 5.654 | **5.599** |
| MSFT | 2.430 | 2.435 | 2.407 | **2.332** | 5.264 | 5.303 | 5.255 | **5.216** |
| NVDA | 3.379 | 3.341 | 3.346 | **3.151** | 6.531 | 6.479 | 6.462 | **6.253** |

- **GBM-B wins on both validation and test for every stock.** On validation it explains 12–20% of MSE relative to the training mean, against 4–10% for the linear models. Most of the gain comes from within-bar trade information, chiefly `count_imb`: shuffling that whole feature group raises validation MSE by 25–41%, against 3–6% for the opening and history features.
- **GBM-A shows that the model shape alone adds little.** It modestly beats Kyle and dynamic on validation for AAPL and MSFT. Its flow-response curve is concave (steep near zero flow, then flattening), not linear, and is slightly steeper when opening depth is thin.
- **GBM-B is consistent from day to day.** It has lower validation MSE than Kyle on all 12 stock-dates, by 5–22%. The linear and GBM-A gains are small and change sign across days ([validation_daily_metrics.csv](results/validation_daily_metrics.csv) has RMSE and MAE by date for every model).
- **GBM-B's edge holds in every liquidity bucket.** It has the lowest RMSE in all three opening-depth buckets and all three opening-spread buckets for every stock. The spread cutoffs are training-date tertiles, set the same way as Person 3's depth cutoffs. Spreads widened after training, so the wide bucket holds about half to two thirds of the validation bars.
- **Per-feature permutation picks out `count_imb`.** Shuffling it alone raises validation MSE by 20–34%, followed by `trade_count` at 2–5%. Every other feature is below about 1.5%. Correlated flow measures can stand in for each other, so the grouped test is the better guide to how much the model relies on each feature family.
- **The models measure contemporaneous impact, not a forecast.** As a robustness check, the same LightGBM was refit with GBM-B's tuned hyperparameters but only the 22 opening/history features. It does no better than the training mean on validation (R² from −1.15% to −0.10%). The explanatory power comes from trades inside the bar, so the report should present these as impact estimates. This check is not a headline model and is not scored on test.
- **The test week (Feb 25–28, 2020) is the start of the COVID-19 sell-off.** The response's standard deviation is about 3–3.5 times its training level, so every model's test RMSE is much higher. The model ranking holds, but the gains are smaller in relative terms. AAPL's GBM-B edge over Kyle on test is only 0.4% in RMSE.
- **The audit passes.** Every input comes from Sam's contract, the splits are strictly chronological, and tuning used training dates only. A placebo model trained on a shuffled response has no validation skill (R² between −0.6% and 0.2%), and Person 3's predictions were reproduced exactly.

None of these models may use the closing-quote columns (`mid`, `bid`, `ask`, `bsize`, `asize`, `spread_bps`, `depth_imbalance` and `vwap`), because they reveal the response.
