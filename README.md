# EdgeCheck · Backtest validation and overfitting

The best of 1,200 strategies on historical Google shares achieved an annualized Sharpe of **1.64** in sample. On the later holdout its Sharpe was **−0.49**, placing it **1,150th out of 1,200**. EdgeCheck lets you repeat that selection audit on your own candidate returns and build training splits that respect forward-label overlap.

## Install and reproduce

From the extracted project directory, using Python 3.10 or later:

```bash
python -m pip install ".[equities,audit]"
python -m unittest discover -s tests -v
python audit/run.py
```

The distribution name is `edgecheck-validation` and the import name is `edgecheck`. A base installation with `pip install .` includes Parquet and Binance support. The equities extra adds yfinance, and the audit extra adds plotting. The experiment reads the bundled market data and needs no network or credentials. It rewrites the two figures, the trial ledger, split-level CSCV results and summary in place.

## What the audit found

![Running maximum of annualized in-sample Sharpe over 1,200 nested trials](figures/sharpe-inflation.png)

The first random configuration scored 0.54. Keeping the best result seen so far raised the reported Sharpe to 1.64. This curve depends on the seeded trial order. Its increase measures the payoff to searching this sample and includes any genuine differences among the rules.

![In-sample and holdout ranks of all 1,200 configurations, highlighting the selected winner](figures/rank-scatter.png)

One dot represents one configuration. Rank 1 is best on each axis. The diagonal marks unchanged rank. Spearman rank correlation across all configurations was **0.229**. An overall positive association coexisted with a poor holdout result for the single selected winner.

| Diagnostic | Result | Interpretation |
|---|---:|---|
| Chronological holdout | 584 IS / 399 OOS daily returns | Two intervening signal dates omitted |
| IS winner, trial 178 (zero-based) | 1.640 IS / −0.493 OOS | Annualized with 252 trading days |
| Median holdout Sharpe | −0.092 | Across all 1,200 trials |
| PSR against zero | 0.998 | Single-trial, in-sample diagnostic |
| DSR, 1,200 independent trials assumed | 0.905 | Uses empirical cross-trial Sharpe dispersion |
| DSR, 10 independent trials assumed | 0.983 | Sensitivity scenario; effective count is unknown |
| CSCV PBO on IS history | 48/70 = 68.6% | IS winner ranked at or below the median on the complementary blocks |

The disagreement matters. PSR asks how unusual the selected Sharpe looks against a specified benchmark. CSCV asks how well selection transfers between blocks. The chronological holdout tests the original winner on later observations. Here the latter two diagnostics give little reason to rely on the winner. None of the reported probabilities establishes a posterior probability of a tradable edge.

### Data, timing and assumptions

The bundled `audit/google_daily.parquet` contains all 1,047 daily bars in Matplotlib 3.10.8's historical GOOG snapshot, August 19, 2004 through October 14, 2008. The archive preserves the source OHLC, adjusted close and volume. The experiment uses a fixed asset chosen with hindsight. It has **survivorship and asset-selection bias**. A backtest built from today's S&P 500 membership also omits historical departures and introduces future membership information. Use dated membership and delisting returns for universe-level claims. [Original market-data snapshot](https://github.com/matplotlib/matplotlib/blob/v3.10.8/lib/matplotlib/mpl-data/sample_data/goog.npz)

1. At close on day t, compute volatility-scaled momentum at eight horizons (1, 2, 3, 5, 10, 20, 40 and 60 bars), log volume relative to the trailing 20-day median, and the close's location in the daily range. Clip each feature to ±5.
2. Seed 2047 generates 1,200 rules. Each uses two to five random features, signed unit-length weights and a random threshold. A logistic transform maps its score to a fractional long position between zero and one. All trials share the same dates. No model fits use future observations.
3. Enter or rebalance at the next open. Credit the adjusted open-to-open return from t+1 to t+2. Charge 5 basis points per unit of absolute change in target weight, including entry from cash. This turnover proxy ignores weight drift, market impact and terminal liquidation. Cash earns zero. Exposure and trading costs carry continuously across analysis boundaries.
4. Allocate the first roughly 60% to selection, rounding down to eight whole CSCV blocks. The last selection signal is March 12, 2007 and the first holdout signal is March 15. Select once by IS Sharpe. Rank every frozen rule on the same later dates. CSCV uses only the selection period.

Inspect `audit/trials.csv` for configuration weights, thresholds and both scores and ranks. Columns w0–w9 follow the feature order above. `audit/cscv.csv` records each split's winners and complementary percentiles. `audit/results.json` records headline metrics. The source is fixed so a later vendor adjustment cannot silently change these figures.

## Load market data

```python
import pandas as pd
from edgecheck.data import equity_daily, binance_day

bars = pd.read_parquet(equity_daily("MSFT", "2020-01-01", "2024-01-01"))
candles = pd.read_parquet(binance_day("BTCUSDT", "2025-01-02", interval="1h"))
trades = pd.read_parquet(binance_day("BTCUSDT", "2025-01-02", kind="trades"))
```

Yahoo returns adjusted daily OHLC and vendor volume for one symbol over a start-inclusive, end-exclusive range. Binance returns one UTC day of spot klines or raw individual trades. The loader handles Binance's switch from millisecond to microsecond spot timestamps on January 1, 2025 and streams CSV chunks into Parquet. Pass `root=` to choose the cache directory and `refresh=True` to replace a partition after a successful fetch. An unavailable archive or empty equity download raises an error. [yfinance download](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html) · [Binance archive specification](https://github.com/binance/binance-public-data)

## Purge labels before fitting

```python
from edgecheck import walk_forward, cpcv, cpcv_paths

folds = list(walk_forward(500, min_train=200, test_size=50, horizon=5, embargo=2))
splits = list(cpcv(500, groups=6, test_groups=2, horizon=5, embargo=2))
paths = cpcv_paths(6, 2)  # shape (5, 6)
```

Indices refer to **sorted unique decision dates**. Split a multi-asset panel by its date axis and map whole dates back to rows. Supply only observations with realized labels. A label at i uses the closed interval [i, i+h]. Touching endpoints overlap. For variable horizons pass a one-dimensional integer array `label_end` of actual last information positions, which overrides the fixed horizon. Fit preprocessing and models separately on each fold's training rows.

Walk-forward trains on earlier rows whose label endpoint plus embargo precedes the test start. Its last test fold may be shorter. CPCV holds out every combination of test groups and removes train intervals touching any held-out interval, including the additional embargo after each held-out endpoint. It retains eligible dates between disjoint test blocks. For path p and group g, use that group's predictions from split `paths[p, g]`. Each group/split assignment appears once across paths. CPCV can train on dates later than held-out dates. Walk-forward provides the deployment-order simulation.

## Statistics API

```python
from edgecheck import sharpe, psr, dsr, cscv, information_coefficient

# R is a complete DataFrame: ordered dates x candidate periodic excess returns.
s = R.apply(sharpe)
winner = R[s.idxmax()]
single_trial_probability = psr(winner, benchmark=0)
search_adjusted_probability = dsr(winner, s, independent_trials=len(s))
# Use a common whole-block window, explicitly dropping trailing remainder.
pbo, split_details = cscv(R.iloc[:len(R) // 8 * 8], blocks=8)

# Both panels have identical date and asset axes. Pair signal[t] with its
# realized forward return. Use an overlap-aware bandwidth for h-day labels.
daily_ic, mean_ic, nw_se = information_coefficient(signals, forward, lags=h-1)
daily_rank_ic, mean_rank_ic, rank_nw_se = information_coefficient(signals, forward, lags=h-1, rank=True)
```

- **Sharpe, PSR and DSR.** Supply excess returns at one consistent frequency. Only the descriptive Sharpe takes an annualization multiplier. PSR uses sample standard deviation, bias-corrected skewness and Pearson kurtosis. DSR compares PSR against the approximate expected maximum under a zero-Sharpe null, using all candidate periodic Sharpes and a specified independent trial count. Correlated trials make that count uncertain. Serial dependence can also invalidate PSR/DSR uncertainty estimates. [Bailey and López de Prado, The Deflated Sharpe Ratio](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf)
- **CSCV.** Use a finite dates-by-strategies matrix and an even number of equal contiguous blocks. Every half-block combination selects its best Sharpe and evaluates that winner on the complement. OOS percentile is the ascending average rank divided by the number of trials plus one. An exact median counts as overfitting. Tied IS winners share the split weight. The implementation rejects undefined constant-return Sharpes. Classic CSCV evaluates an already generated candidate return matrix. For learned strategies, construct leakage-controlled predictions upstream. Runtime grows with the number of half-block combinations. [Bailey et al., The Probability of Backtest Overfitting](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf)
- **IC and rank-IC.** Calculate Pearson or Spearman correlation across assets on each date, then average dates equally. Missing assets are removed pairwise before ranking and ties receive average ranks. The SE of the mean uses Bartlett-weighted Newey–West autocovariances with denominator T. Select lags for the dependence in the daily IC series. A starting point for overlapping h-day labels is h−1. Every included date must have a defined cross-sectional correlation. The single-stock audit has no cross-sectional IC.
