# Person 3 report contribution: traditional modeling

**Integration note:** This contribution belongs after Yujie and Sam. The PDF is a two-page source for the team report, not the full submission. The integrated report must remain at most six pages.

## Introduction and motivation
We investigate whether opening liquidity changes the five-second association between signed trading and midpoint returns in AAPL, MSFT and NVDA. A constant linear slope is transparent but assumes the same response in different market states. Interacting signed flow with opening spread, total displayed depth and trailing volatility tests that restriction while retaining interpretable coefficients. The sample consists of 18 February 2020 dates. All model choices and scaling use the first ten dates; four subsequent dates provide validation, and four final dates remain reserved for Person 4 to score.

## Method
The response is 10,000 times the log ratio of closing to opening midpoint over the same five-second trade window. Flow is net buyer-initiated shares divided by 1,000. We fit separate-stock OLS models on identical complete-case rows. Dynamic lambda is the baseline flow coefficient plus flow-state interaction coefficients times standardized log spread, log total depth, and log(1 + one-minute realized volatility). Main effects, opening imbalance, trailing ten-second return and a quadratic session clock are controls. Training moments are frozen; no target, closing quote or split flag enters the design. The signed-log sensitivity check compresses large flows. CR1 intervals cluster by date; only ten clusters make inference exploratory. The common sample excludes incomplete opening histories, making coverage sensitivity important.

The full feature equations, OLS derivation, date-cluster covariance, and execution-cost assumptions are in the notebook.

## Validation findings
AAPL: training Kyle slope 0.182 bp per 1,000 net bought shares; validation RMSE 2.113 bp (Kyle), 2.099 bp (dynamic), and 2.105 bp (signed log). The dynamic RMSE change is +0.67% improvement; dynamic has lower daily MSE on 4 of 4 validation dates.

MSFT: training Kyle slope 0.153 bp per 1,000 net bought shares; validation RMSE 2.430 bp (Kyle), 2.435 bp (dynamic), and 2.421 bp (signed log). The dynamic RMSE change is -0.21% improvement; dynamic has lower daily MSE on 2 of 4 validation dates.

NVDA: training Kyle slope 0.305 bp per 1,000 net bought shares; validation RMSE 3.379 bp (Kyle), 3.341 bp (dynamic), and 3.348 bp (signed log). The dynamic RMSE change is +1.12% improvement; dynamic has lower daily MSE on 4 of 4 validation dates.

## Provisional conclusion
The liquidity-dependent model does not dominate across all stocks. AAPL and NVDA show modest validation improvements over constant Kyle, while MSFT does not. Signed-log flow is competitive, demonstrating that tail compression can matter as much as added states. The partial log-depth interaction is negative for all three stocks, but the NVDA interval includes zero; depth dependence is not established uniformly. These results connect the Kyle linear benchmark with the depth motivation in Cont, Kukanov and Stoikov, while showing that added interpretability does not guarantee lower later-date error. Within-bar flow is unavailable at the open, and estimated trade signs, omitted quote events and common news prevent a causal interpretation. Execution sensitivity combines half-spread with half the fitted endpoint response under a linear-ramp assumption; it is not observed trading cost. Extend the sample, verify quote-size units, distinguish individual order effects from aggregate flow, and test longer-horizon decay. Person 4 must add the ML and reserved-test results before any overall model or execution recommendation.

## References and their role
Kyle motivates the constant flow slope; Cont et al. motivate state dependence; Almgren–Chriss motivate separating price impact and execution cost.

Kyle, A. S. (1985). Continuous Auctions and Insider Trading. Econometrica, 53(6), 1315–1335. https://doi.org/10.2307/1913210

Cont, R., Kukanov, A., and Stoikov, S. (2014). The Price Impact of Order Book Events. Journal of Financial Econometrics, 12(1), 47–88. https://arxiv.org/abs/1011.6402

Almgren, R., and Chriss, N. (2001). Optimal Execution of Portfolio Transactions. Journal of Risk, 3(2), 5–39. https://doi.org/10.21314/JOR.2001.041
