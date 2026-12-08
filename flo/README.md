# Florence Liu — Person 3

This section follows Yujie's TAQ engineering and Sam's q feature panel / EDA. Person 3 owns traditional modeling, market impact interpretation, and a contribution to the introduction, literature review and conclusion. Sam's and Yujie's files are unchanged.

## Start here

- [Executed notebook](Part3_Traditional_Models.ipynb) — equations, derivation, modeling, validation, liquidity regimes and execution sensitivity.
- [HTML export](Part3_Traditional_Models.html) — the same notebook with embedded tables and three custom charts; download and open in a browser.
- [Two-page report contribution](Person3_Report.pdf) and [editable report prose](report_section.md) — incorporate into the polished team report, which must be at most six pages overall.
- [Assignment and full pasted rubric](assignment_rubric.txt) — assignment text preserved from the supplied page, with account navigation removed. Formula glyphs missing in the paste have not been invented. The untouched paste is also saved in the parent workspace.

## Run

Use Python 3.10+ and an ordinary Python Jupyter kernel. From the repository root:

```bash
python -m pip install -r flo/requirements.txt
python -m unittest discover -s flo -v
jupyter nbconvert --to notebook --execute --inplace flo/Part3_Traditional_Models.ipynb
jupyter nbconvert --to html flo/Part3_Traditional_Models.ipynb
```

The notebook reads `sam/part1_q_output/taq_5s_full_panel.csv.gz` and `feature_columns.csv` locally. No database login, q installation, or new data download is needed. It also works when launched inside `flo/`. The original source snapshot is commit `00f7f01`; a SHA-256 hash of the actual input is in `results/provenance.json`. Exact library versions used for the delivered execution are in `results/environment.txt`.

The delivered notebook executes in approximately 15 seconds on this machine, including analysis and exports; the exact measured time is recorded in its metadata. This measures only Person 3 with cached upstream data. The team's combined notebook must still be timed against the 15-minute assignment limit.

## Timing decision and methods

Yujie's original label is the **next** five-second return. Sam rebuilt the data and deliberately changed the response to the midpoint return **during the same five seconds as the trades**. This notebook uses Sam's current panel and validates the label and opening-feature shifts before fitting. It rejects a forward-label panel. Do not merge the old and new target definitions.

All fits are per stock. Constant Kyle OLS and dynamic OLS use signed flow in thousands of shares and a response in bp. The dynamic flow slope interacts with training-standardized log opening spread, log opening total depth and log(1 + historical volatility), plus state main effects and simple controls. A signed-log-flow sensitivity and training-mean reference are included. Date-cluster confidence intervals use only ten training clusters and are exploratory.

Every model is fitted and evaluated on the same complete-case sample. The common sample retains 139,721 training bars, 55,892 validation bars and 55,906 reserved-test bars. Excluding opening histories can materially change errors despite high retained coverage; `results/coverage_sensitivity.csv` makes that visible. No imputation, target scaling, shuffled CV or validation-driven parameter tuning is used.

## Main validation finding

| Stock | Kyle RMSE (bp) | Dynamic RMSE (bp) | Signed-log RMSE (bp) |
|---|---:|---:|---:|
| AAPL | 2.113 | 2.099 | 2.105 |
| MSFT | 2.430 | 2.435 | 2.421 |
| NVDA | 3.379 | 3.341 | 3.348 |

State dependence helps modestly for AAPL and NVDA, and does not improve MSFT RMSE. The flow-depth interaction is negative in all three fits; NVDA's interval includes zero. Results describe contemporaneous association. Within-bar flow is unavailable at the open; individual-order causal impact and strategy profitability are not identified. The execution-cost table is explicitly a linear-ramp sensitivity calculation with stated omissions, not observed implementation shortfall.

## Person 4 integration

- `results/comparison_rows.csv.gz`: all eligible Sam-panel keys with `common_row`; use the true rows for the matched comparison.
- `results/linear_predictions.csv.gz`: unique `(symbol, timestamp)` keys and frozen training-fit predictions for all splits, without any target column.
- `results/linear_models.json`: training state moments, depth cutoffs, coefficients and fit dates. Load using `traditional_models.load_bundle`; no pickle is needed.
- `results/model_metrics.csv`: training and validation only. **The final test is not scored.**
- `results/coefficients.csv`: parameter estimates, date-cluster standard errors and intervals.
- Other CSVs contain sample coverage, day-by-day validation, flow bins and liquidity / child-order sensitivity.

For gradient boosting, use the same response and the same exported keys; the ML model may use Sam's other allowed predictors with training-only missing-value handling. Preserve the original whole-date train/validation/test split. If choosing a train-plus-validation refit before the final test, refit every comparison model under that same protocol. Freeze choices, then score test once. Do not compare a refitted ML model against a different training horizon without disclosing it.

```python
from traditional_models import fit_models, predict_models
# final_fit_rows: Sam's common rows on train + validation dates only
# test_features: common test rows; response column is unnecessary
refitted_models, coefficients = fit_models(final_fit_rows)
test_predictions = predict_models(test_features, refitted_models)
```

## Rubric handoff

| Requirement | Person 3 contribution / remaining integration |
|---|---|
| Tables and graphs | Multiple labeled tables and three custom Matplotlib figures are embedded. |
| Motivation and references | Kyle, Cont–Kukanov–Stoikov, and Almgren–Chriss are connected to the models and execution discussion. |
| Equations and depth | Every used feature, both models, marginal slopes, OLS derivation, cluster covariance and metrics are defined. |
| Look-ahead handling | Opening liquidity and trailing histories; within-bar flow explicitly contemporaneous; chronological split and train-only transformations. |
| Market impact | Liquidity-dependent slopes and half-spread plus linear-ramp response sensitivity; causal and cost limits stated. |
| Notebook quality | Executed successfully; runtime recorded; module, dependencies and focused checks included. |
| Conclusion | Validation findings and future extensions drafted; add Person 4's ML and final-test results. |
| kdb+ | Upstream Sam/Yujie q work supplies this; Person 3 does not claim new q analytics. |
| Innovation | Empirical state-dependence / tail-sensitivity comparison; no claim of a new theory or guaranteed rubric score. |
| Submission | Integrate one notebook + its HTML + polished PDF of at most six pages; verify full-team runtime. |
