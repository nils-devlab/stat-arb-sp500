# Statistical Arbitrage on the S&P 500: A Machine Learning Replication

A modular, production-style Python implementation replicating the seminal paper **"Deep neural networks, gradient-boosted trees, random forests: Statistical arbitrage on the S&P 500"** by *Krauss, Do, and Huck (2017)*.

---

## Data Pipeline & Survivorship-Bias Mitigation

To replicate the methodology of the original study without commercial databases (CRSP/Datastream), the ingestion pipeline combines two historical datasets.
1. **Point-in-Time Index Constituents (`1996–2018`):** Historical S&P 500 membership snapshots are transformed into a monthly binary indicator matrix (`Month_End × Ticker`) to ensure each rolling training/testing window only trades stocks actually listed in the index at that point in time. (Credit to repository [fja05680/sp500](https://github.com/fja05680/sp500))
2. **Split- & Dividend-Adjusted Prices (`Quandl WIKI`):** historical `adj_close` series (including delisted companies) are chunk-filtered and cached in Parquet format. (Credit to kaggle dataset [Quandl WIKI Prices US Equites](https://www.kaggle.com/datasets/marketneutral/quandl-wiki-prices-us-equites))

---

## Project Structure

```text
stat-arb-sp500/
├── configs/
│   └── config.yaml                  # Hyperparameters, window sizes, and file paths
├── data/
│   ├── raw/                         # Raw Quandl WIKI CSV & S&P 500 constituent history
│   └── processed/
│       └── sp500_adj_close.parquet         # Cleaned (Date x Ticker) adjusted price matrix
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # Point-in-time binary matrix, auto-mapping & Parquet ingestion
│   ├── features.py                  # to be implemented
│   ├── models.py                    # to be implemented
│   ├── backtest.py                  # to be implemented
│   └── evaluate.py                  # to be implemented
├── results/
│   ├── equity_curve.html            # to be implemented
│   └── metrics_summary.csv          # to be implemented
├── main.py                          
├── requirements.txt                 # Pinned dependencies
└── README.md
```

---

## Implementation Roadmap

The following roadmap is AI-generated and may be subject to change at any time.

### Phase 1: Data Engineering & Configuration
- [x] Set up isolated virtual environment and project structure.
- [x] Build `src/data_loader.py` to generate the point-in-time S&P 500 binary constituent matrix (`1996–2018`).
- [ ] Implement automated ticker reconciliation and chunked `adj_close` ingestion with `.parquet` caching.
- [ ] Externalize dates, rolling window lengths (`750` train / `250` test), and portfolio sizes in `configs/config.yaml`.

### Phase 2: Feature & Target Pipeline
- [ ] Implement vectorized calculation of the $31$ multi-period lagged returns across 19 non-overlapping study periods in `src/features.py`.
- [ ] Compute daily cross-sectional median returns and align forward binary targets $Y_{i,t+1}$ without look-ahead bias.
- [ ] Validate data integrity (`NaN` filtering, `float32` downcasting, and strict 1,000-day window completeness).

### Phase 3: Model Architecture & Wrapper
- [ ] Implement a unified model interface in `src/models.py` for:
  - **RAF:** Random Forest Classifier (`1,000` trees, `max_depth=20`, `max_features='sqrt'`)
  - **GBT:** Histogram-Based Gradient Boosted Trees
  - **DNN:** Multi-Layer Perceptron (`31-31-10-5` topology inside a `StandardScaler` pipeline)
  - **ENS1:** Equally weighted probability ensemble ($\frac{1}{3}\sum_{m} \hat{p}_{i,t+1}^{(m)}$)

### Phase 4: Rolling-Window Backtester
- [ ] Build the non-overlapping rolling-window loop (`750` training days, `250` out-of-sample trading days) in `src/backtest.py`.
- [ ] Construct daily dollar-neutral portfolios: Long top $k=10$ highest-probability stocks, Short bottom $k=10$ lowest-probability stocks.
- [ ] Integrate turnover tracking and transaction cost deductions (`5 bps` per half-turn / `10 bps` round-trip).

### Phase 5: Evaluation & Reporting
- [ ] Compute annualized return, volatility, Sharpe ratio, Sortino ratio, Calmar ratio, and Maximum Drawdown in `src/evaluate.py`.
- [ ] Generate interactive Plotly equity curves comparing all four ML strategies against the S&P 500 benchmark across market regimes (Dot-com bubble, 2008 GFC, post-2010).

---

## Reference

* **Original Paper:** Krauss, C., Do, X. A., & Huck, N. (2017). *Deep neural networks, gradient-boosted trees, random forests: Statistical arbitrage on the S&P 500*. European Journal of Operational Research, 259(2), 689–702. [https://doi.org/10.1016/j.ejor.2016.10.031](https://doi.org/10.1016/j.ejor.2016.10.031)
* **S&P 500 Historical Constituents:** `fja05680/sp500` – *S&P 500 Historical Components & Changes*. [https://github.com/fja05680/sp500](https://github.com/fja05680/sp500)
* **Historical Equity Prices:** *Quandl WIKI Prices (US Equities)* via Kaggle. [https://www.kaggle.com/datasets/marketneutral/quandl-wiki-prices-us-equites](https://www.kaggle.com/datasets/marketneutral/quandl-wiki-prices-us-equites)