# Person 4 report contribution: gradient boosting, model comparison and validation

**Integration note:** This section follows Person 3's traditional models. It is about 1.5 pages of source text for the team report, which must stay within six pages overall. Table 1 can replace Person 3's validation paragraphs, because it repeats their numbers on the same rows. The executed notebook is `kevin/Part4_Gradient_Boosting.ipynb`.

## Machine-learning model

We ask whether a flexible model explains the five-second midpoint response better than the Kyle and dynamic linear models, and which market-state information it uses. We fit LightGBM (Ke et al., 2017), a gradient-boosted ensemble of regression trees (Friedman, 2001):

$$\hat y(x) = \hat y_0 + \eta \sum_{m=1}^{M} f_m(x),$$

where each $f_m$ is a tree with at most $L$ leaves, fitted to the current squared-error residuals, and $\eta = 0.05$ is the learning rate. A candidate split is scored by its second-order gain

$$\text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right],$$

where $G$ and $H$ are the sums of gradients and Hessians on each side of the split and $\lambda$ is an L2 penalty on the leaf values. Each leaf value is $w = -G/(H+\lambda)$. Missing inputs are routed to whichever branch lowers the training loss, so no imputation is fitted.

To keep the comparison fair, every design choice is inherited from Person 3. We use the same complete-case rows (139,721 training, 55,892 validation and 55,906 test bars), the same whole-date split (10 / 4 / 4 dates), the same same-window response in bp, one model per stock, and the same metric definitions. Two nested feature sets separate *model shape* from *information*. **GBM-A** uses exactly Person 3's eight inputs, so any gain over the dynamic model comes from nonlinearity alone. **GBM-B** uses all 37 features in Sam's feature contract, excluding `symbol` and `weekday`.

The hyperparameters are tuned without touching the validation dates. A 12-point grid is evaluated on expanding whole-date folds inside the training period: fit on dates $1,\dots,k-1$ and evaluate on date $k$, for $k = 7,\dots,10$. The grid covers $L \in \lbrace 15, 31, 63\rbrace$, a minimum of 200 or 1,000 rows per leaf, and $\lambda \in \lbrace 0, 10\rbrace$. Training stops early after 100 rounds without improvement. The final fits use only the ten training dates and are then frozen, and the test dates are scored once at the end. Person 3's models have no tuned parameters, so the validation dates are untouched out-of-sample data for every model.

## Results

**Table 1.** RMSE in bp on identical rows. $R^2$ is measured against the training-mean prediction.

| Stock | Split | Kyle | Dynamic | GBM-A | GBM-B | GBM-B $R^2$ | Kyle $R^2$ |
|---|---|---:|---:|---:|---:|---:|---:|
| AAPL | Validation | 2.113 | 2.099 | 2.089 | **2.009** | 15.9% | 6.9% |
| MSFT | Validation | 2.430 | 2.435 | 2.407 | **2.332** | 12.2% | 4.7% |
| NVDA | Validation | 3.379 | 3.341 | 3.346 | **3.151** | 20.1% | 8.1% |
| AAPL | Test | 5.623 | 5.608 | 5.654 | **5.599** | 4.5% | 3.7% |
| MSFT | Test | 5.264 | 5.303 | 5.255 | **5.216** | 3.5% | 1.8% |
| NVDA | Test | 6.531 | 6.479 | 6.462 | **6.253** | 11.8% | 3.8% |

On validation, GBM-B lowers mean squared error relative to Kyle by 9.6% (AAPL), 7.8% (MSFT) and 13.0% (NVDA). By comparison, the dynamic model's change ranges from −0.4% to 2.2%, and GBM-A's from 1.9% to 2.2%. The gain is stable: GBM-B beats Kyle on all 12 stock-dates, by 5% to 22% in MSE. It also has the lowest RMSE in every opening-spread bucket and every opening-depth bucket, with tertile cutoffs set on training dates. Nonlinearity alone helps only a little. GBM-A's estimated flow response is concave, steep near zero flow and flattening for large imbalances, which is consistent with the concave impact documented by Tóth et al. (2011). It is also slightly steeper when opening depth is thin, in line with Cont, Kukanov and Stoikov (2014). Its validation MSE, however, differs from the dynamic model's by at most 2.3 percentage points, and it is slightly worse for NVDA.

**What drives the gain.** Permutation importance measures the change in validation MSE when one feature (or one group of features) is randomly shuffled:

$$\Delta_j = 100\left(\frac{\text{MSE}_{\pi(j)}}{\text{MSE}} - 1\right).$$

Shuffling the within-bar trade features as a group raises MSE by 25–41%. Shuffling the opening-book and history features raises it by only 3–6%. A single feature dominates: shuffling `count_imb`, the buy-minus-sell imbalance in classified trade *counts*, raises MSE by 20–34%. Shuffling the share-weighted `signed_volume` alone raises MSE by less than 0.5%, because the correlated flow measures that remain can stand in for it. This echoes Jones, Kaul and Lipson (1994), who find that the number of transactions, rather than their size, carries the information in volume. SHAP values (Lundberg and Lee, 2017) give the same ranking.

**Test week.** The four test dates (February 25–28, 2020) are the start of the COVID-19 sell-off. The standard deviation of the response is 3.1–3.5 times its training level, so every model's test RMSE is more than twice its validation RMSE. GBM-B remains the best model for all three stocks, but its advantage over Kyle shrinks to 0.8% (AAPL), 1.8% (MSFT) and 8.3% (NVDA) in MSE. The dynamic model's test result is mixed: it is better than Kyle for AAPL and NVDA but worse for MSFT. Models fitted in calm markets carry over only partially to a volatility regime they never saw.

## Look-ahead and validation audit

Person 4 checked the whole pipeline for look-ahead bias.

- Every input appears in Sam's feature contract. The closing-quote columns (`mid`, `bid`, `ask`, sizes, closing spread and imbalance, and `vwap`) are excluded, because the response equals the log change in `mid` exactly and the bar's VWAP measured from the closing mid has a −0.77 correlation with the response.
- The opening-book features are asserted to equal the previous bar's closing values.
- All splits are whole dates in chronological order, and no rows are shuffled across time.
- Tuning, tree counts and liquidity cutoffs use training dates only.
- A placebo model trained on a randomly shuffled response has no validation skill ($R^2$ between −0.6% and 0.2%).
- Person 3's predictions are reproduced exactly on all 251,519 common rows.

**These models measure contemporaneous impact, not a forecast.** The trade features describe executions inside the same bar as the response. When LightGBM is refit, with GBM-B's tuned settings, on the 22 features known at the bar's open, its validation $R^2$ is between −1.2% and −0.1%. Information available at the open alone therefore does not predict the bar's midpoint move. All of the explanatory power comes from same-bar order flow, so the results describe how prices respond to observed flow and cannot be traded as a signal on their own.

## Conclusion contribution

A flexible model that sees the full order-flow picture explains roughly 2.5 times as much of the five-second midpoint variance as the Kyle benchmark on the validation dates, and it remains the most accurate model during the February 2020 volatility shock. The improvement comes mainly from *information* (trade-count imbalance and trading intensity) rather than from nonlinearity in signed volume. Liquidity-dependent slopes in either a linear or a tree model add little. For execution, this suggests that the short-run price response is more closely tied to the number of trades on each side of the market than to their total size. A cost model that scales impact with shares alone may therefore misstate the cost of splitting a parent order into many child orders. Two limitations remain. The models estimate association with aggregate flow, not the causal impact of a single order. And the 18-day sample covers only one calm month followed by one stress week. Natural extensions are a longer sample with rolling refits, and forecasting the *next* bar's return using only information available at the open.

## Additional references

Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. *Annals of Statistics*, 29(5), 1189–1232.

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., and Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *Advances in Neural Information Processing Systems*, 30.

Lundberg, S. M., and Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems*, 30.

Jones, C. M., Kaul, G., and Lipson, M. L. (1994). Transactions, Volume, and Volatility. *Review of Financial Studies*, 7(4), 631–651.

Tóth, B., Lempérière, Y., Deremble, C., de Lataillade, J., Kockelkoren, J., and Bouchaud, J.-P. (2011). Anomalous Price Impact and the Critical Nature of Liquidity in Financial Markets. *Physical Review X*, 1, 021006.

(Kyle, 1985, and Cont, Kukanov and Stoikov, 2014, are listed in Person 3's section.)
