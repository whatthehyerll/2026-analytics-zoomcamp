# Buy-only Monthly Investing with an ML Tilt

**Can machine learning improve how monthly savings are allocated compared with simply investing in a global index fund every month?**

Capstone project for the [Stock Markets Analytics Zoomcamp](https://github.com/DataTalksClub/stock-markets-analytics-zoomcamp) (2026 cohort).

**Project status: Attempt 02 — End-to-end pipeline implemented, daily backtesting completed, and robustness analysis conducted.**

---

## 1. Problem Description

I am a long-term, **buy-only investor**: I invest a fixed amount every month and do not sell existing holdings.

Traditional short-term trading strategies often involve buying and selling assets over relatively short holding periods. This project reframes the problem around long-term accumulation:

> Can a machine learning model improve the allocation of monthly contributions by identifying assets that are more likely to outperform a global equity benchmark over the next six months?

The model estimates the probability that each asset will outperform the FTSE All-World benchmark over the next 126 trading days.

Monthly contributions are allocated between:

- **Core:** A fixed allocation to diversified index ETFs.
- **Satellite:** Individual large-cap stocks selected using model predictions.

The project evaluates whether this ML-based allocation improves portfolio performance compared with passive and non-ML alternatives.

### Key differences from the course setup

- Long-term monthly investment decisions instead of short-term trading.
- Six-month relative-performance prediction horizon.
- Buy-only accumulation instead of regular buying and selling.
- A mixed universe of US and European-listed assets.
- Relative performance against a global benchmark rather than absolute price growth.

---

## 2. Data Sources and Investment Universe

### Data sources

| Source | Data | Access |
|---|---|---|
| Yahoo Finance (yfinance) | Daily adjusted prices for 15 assets and VIX | `yf.Ticker().history(auto_adjust=True)` |
| FRED | US 10-year and 1-year Treasury yields (`DGS10`, `DGS1`) | Public data |

Prices are adjusted for dividends and stock splits using Yahoo Finance's `auto_adjust=True` setting.

Data is cached locally in `data/` and is not committed to GitHub.

### Investment universe

Defined in `config.py`.

| Group | Tickers |
|---|---|
| Benchmark | `VWRL.AS` — Vanguard FTSE All-World |
| Core | `VWRL.AS`, `SPY`, `QQQ`, `EXS1.DE` |
| Satellite | `MSFT`, `AAPL`, `GOOG`, `NVDA`, `AMZN`, `META`, `BRK-B`, `LLY`, `AVGO`, `V`, `JPM` |

The benchmark ETF has price history beginning in May 2012. Consequently, observations before its listing are unavailable for benchmark-relative modelling.

### Feature engineering

The modelling dataset contains **34 features**.

| Feature group | Features | Description |
|---|---|---|
| Growth | `growth_21d`, `growth_63d`, `growth_126d`, `growth_252d` | Historical price momentum |
| Relative growth | `rel_growth_126d` | Asset growth relative to benchmark growth |
| Technical | `vol_63d` | Annualised volatility of daily returns |
| Technical | `rsi_14` | 14-day Relative Strength Index |
| Technical | `dist_52w_high`, `dist_52w_low` | Distance from 52-week high and low |
| Macro | `DGS10`, `term_spread` | 10-year yield and 10Y–1Y yield spread |
| Macro | `dgs10_chg_63d` | Three-month change in the 10-year yield |
| Macro | `VIX`, `vix_chg_21d` | Market volatility level and one-month change |
| Benchmark | `bench_drawdown` | Benchmark drawdown from its historical high |
| Cross-sectional ranks | `rank_*` | Monthly percentile ranks across assets |
| Dummy variables | `month_name_*`, `asset_group_*` | Calendar month and asset group |

The prediction target is:

`is_outperform_6m`

It is labelled 1 when an asset outperforms the benchmark over the following 126 trading days, and 0 otherwise.

Observations without a complete future outcome remain NaN and are excluded from model training.

---

## 3. Data Processing and Timing

The pipeline follows these steps:

1. Load daily adjusted prices and macroeconomic data.
2. Calculate per-asset price and technical indicators.
3. Calculate benchmark-relative features.
4. Merge macroeconomic observations using backward-looking date alignment.
5. Create monthly observations using each asset's first available trading day.
6. Calculate cross-sectional ranks and categorical features.
7. Generate the six-month forward-looking target.

All rolling and shift operations are performed within each ticker group to prevent observations from different assets from mixing.

### Decision and execution timing

A key improvement in Attempt 02 is the separation of signal generation and trade execution.

- **Signal date:** Each asset's first available trading day of the month.
- **Decision date:** The latest available signal date across the assets for that month.
- **Execution date:** The next actual trading day for each individual asset after the decision date.

This means the portfolio does not assume that a signal generated using closing prices can be executed at the same closing price.

Daily portfolio values are calculated using the latest available market prices, with prices carried forward when an individual exchange is closed.

### Macroeconomic data alignment

Treasury yield observations are shifted by one observation as a conservative measure to reduce the risk of using information that may not have been available at the decision time.

VIX observations use the same-day market close.

This is not a full reconstruction of historical publication timestamps. FRED observation dates and actual release times may differ.

---

## 4. Modelling

### Temporal split

| Dataset | Period |
|---|---|
| Training | Up to December 2019 |
| Validation | January 2020 – December 2021 |
| Test | January 2022 onwards |

A six-month embargo is applied before each training boundary to prevent overlapping future labels from leaking across time periods.

### Models and selection

| Component | Method |
|---|---|
| Models | Decision Tree, Random Forest |
| Hyperparameter tuning | Maximum tree depth from 2 to 8 |
| Selection criterion | Validation precision |
| Final model | Random Forest |
| Selected maximum depth | 4 |
| Prediction threshold | 0.55 |
| Satellite selection | Top 3 eligible assets |

The final model is refitted using the permitted training and validation observations, subject to the six-month embargo.

### Model evaluation

On the labelled test observations:

| Metric | Result |
|---|---:|
| Test observations | 756 |
| Positive base rate | 59.52% |
| Predicted positive observations | 699 |
| Precision | 59.94% |
| Recall | 93.11% |

Test precision was only marginally higher than the positive base rate.

This suggests that the model has limited ability to distinguish outperforming assets from the broader universe. Its high recall is partly associated with predicting a large proportion of observations as positive.

Feature importance was also examined. Benchmark drawdown, Treasury yields, yield changes and term spread ranked among the most influential features.

Feature importance indicates the model's relative reliance on variables, not causal relationships.

---

## 5. Portfolio Strategies and Daily Backtesting

All strategies follow a buy-only approach. Existing holdings are never sold.

The simulation tracks daily portfolio values, cash balances, accumulated units, contributions and transaction costs.

A transaction fee of 0.1% is applied to each purchase.

### Strategy definitions

| Strategy | Allocation |
|---|---|
| **A — Passive Benchmark** | 100% FTSE All-World |
| **B — Equal Core** | Equal allocation across the four core ETFs |
| **C0 — Non-ML Baseline** | 70% core and 30% equally distributed across all satellite stocks |
| **C — ML Allocation** | 70% core and 30% allocated to the top three eligible satellite stocks selected by the model |
| **C_EXCL — Exclusion Sensitivity** | Same as C, but NVDA and META are excluded from satellite allocation |
| **D — ML + Buy the Dip** | Same allocation as C, with doubled monthly contributions when the benchmark is at least 5% below its historical high |

If fewer than three satellite stocks meet the selection threshold, the unused satellite allocation is redirected to the benchmark.

### Performance metrics

- **IRR:** Money-weighted annualised return, accounting for the timing and size of contributions.
- **TWR CAGR:** Annualised time-weighted return, designed to remove the impact of external cash flows.
- **MDD:** Maximum drawdown of the time-weighted portfolio return index.

TWR CAGR and MDD are particularly useful for comparing strategies with the same contribution schedule.

Strategy D receives additional capital and must therefore be interpreted separately from strategies with fixed contributions.

---

## 6. Backtest Results

### Test period

January 2022 – 11 December 2026.

| Parameter | Value |
|---|---:|
| Test duration | 60 monthly decision periods |
| Standard monthly contribution | €1,000 |
| Total contributions for A, B, C0, C and C_EXCL | €60,000 |
| Total contributions for D | €81,000 |
| Transaction fee | 0.1% |
| Execution | Next available trading day |
| Valuation | Daily |

### Overall performance

| Strategy | Total Invested | Final Value | TWR CAGR | MDD | IRR |
|---|---:|---:|---:|---:|---:|
| A — Passive Benchmark | €60,000 | €84,121 | 9.08% | -20.95% | 13.78% |
| B — Equal Core | €60,000 | €85,362 | 9.35% | -25.94% | 14.38% |
| C0 — Non-ML Baseline | €60,000 | €95,375 | 13.92% | -27.89% | 19.00% |
| C — ML Allocation | €60,000 | €98,532 | 14.74% | -32.58% | 20.37% |
| C_EXCL — Exclusion Sensitivity | €60,000 | €94,808 | 13.01% | -26.45% | 18.75% |
| D — ML + Buy the Dip | €81,000 | €142,929 | 14.42% | -32.84% | 21.40% |

All values are based on the same daily accounting framework.

**Important:** Strategy D receives €21,000 more capital than the fixed-contribution strategies. Its final portfolio value should not be directly compared with theirs.

### ML versus non-ML allocation

Strategy C achieved a TWR CAGR of 14.74%, compared with 13.92% for C0.

However, its maximum drawdown was also larger:

- C: -32.58%
- C0: -27.89%

The observed return improvement was therefore accompanied by higher downside risk.

---

## 7. Robustness and Statistical Analysis

### 7.1 Excluding NVDA and META

A sensitivity analysis was conducted to examine how much the ML strategy depended on two high-performing stocks.

NVDA and META were excluded from the satellite allocation, while the original model and its predictions remained unchanged.

| Metric | C | C_EXCL |
|---|---:|---:|
| Final value | €98,532 | €94,808 |
| TWR CAGR | 14.74% | 13.01% |
| MDD | -32.58% | -26.45% |
| IRR | 20.37% | 18.75% |

Excluding these two stocks reduced the annualised return but improved maximum drawdown.

The final value decreased by approximately €3,724.

This suggests that the observed performance advantage was materially influenced by the model's allocation to a small number of high-performing stocks.

**Scope limitation:** This is a portfolio-level exclusion test. The model was not retrained without NVDA and META, so it does not isolate their influence on the model-training process.

### 7.2 Monthly active return analysis

Monthly active returns were calculated by comparing the time-weighted monthly returns of each strategy.

| Comparison | Mean Monthly Active Return | Outperforming Months | T-test p-value | Wilcoxon p-value |
|---|---:|---:|---:|---:|
| C vs C0 | +0.1014% | 33/60 | 0.5203 | 0.4309 |
| C_EXCL vs C0 | -0.0627% | 26/60 | 0.6326 | 0.5029 |
| C vs C_EXCL | +0.1642% | 29/60 | 0.4658 | 0.5658 |

A binomial test was also performed on the proportion of outperforming months:

| Comparison | Outperformance Rate | Binomial p-value |
|---|---:|---:|
| C vs C0 | 55.0% | 0.5190 |
| C_EXCL vs C0 | 43.3% | 0.3663 |
| C vs C_EXCL | 48.3% | 0.8974 |

None of the comparisons demonstrated statistically significant monthly outperformance at the 5% significance level.

The results do not prove that the ML strategy has no benefit. They indicate that the available test period does not provide sufficient statistical evidence of a reliable advantage.

---

## 8. Key Findings

1. **ML allocation showed a higher return in the observed test period.** Strategy C achieved a TWR CAGR 0.82 percentage points above the non-ML baseline.

2. **Higher returns came with higher downside risk.** Strategy C experienced a larger maximum drawdown than C0.

3. **Performance was sensitive to individual stock selection.** Excluding NVDA and META reduced annualised returns but improved drawdown.

4. **Statistical evidence was insufficient.** Monthly active return tests did not establish significant outperformance.

5. **The model's predictive power was limited.** Test precision was only slightly above the positive base rate.

### Overall conclusion

Machine learning showed potential as an asset-allocation tool, but the observed performance advantage was not statistically significant or sufficiently robust to establish a reliable improvement over the non-ML baseline.

The project demonstrates the importance of evaluating not only portfolio returns, but also drawdowns, contribution timing, execution assumptions, model discrimination and sensitivity to individual assets.

---

## 9. Known Limitations

- **Survivorship bias:** The satellite universe consists of today's large-cap stocks. This introduces look-ahead bias in universe construction because an investor in 2013 could not have known today's constituents.
- **Currency exposure:** EUR- and USD-listed assets are mixed without explicit FX conversion.
- **Limited benchmark history:** VWRL.AS data begins in May 2012, limiting the available historical period.
- **Overlapping labels:** Six-month forward-looking labels overlap, reducing the number of independent observations.
- **Common benchmark:** All assets are evaluated against the same benchmark, which can create correlated target labels.
- **Macro release timing:** A one-observation lag is used for Treasury yields, but historical publication timestamps are not reconstructed.
- **Execution assumptions:** The simulation assumes execution at the next available trading day's adjusted closing price. Real-world spreads, intraday price movements and market impact are not modelled.
- **Simplified costs:** A flat 0.1% transaction fee is applied; taxes, FX conversion costs and other broker-specific charges are excluded.
- **Limited test period:** The out-of-sample evaluation covers approximately five years and may not represent different market regimes.

---

## 10. Repository Structure

```text
[2026]_Project_Attempt_02/
│
├── config.py
├── run_pipeline.py
├── run_daily_backtest.py
├── requirements.txt
├── README.md
│
├── src/
│   ├── data_loader.py
│   ├── features.py
│   ├── modeling.py
│   ├── simulation.py
│   └── simulation_daily.py
│
├── notebooks/
│   ├── main_workflow.ipynb
│   └── all_in_one_colab.ipynb
│
├── data/       # Local cached data; not committed
├── outputs/    # Generated results; not committed
└── .venv/      # Local Python environment; not committed
```

---

## 11. How to Run

### Requirements

- Python 3.12
- Dependencies listed in `requirements.txt`

### Installation

```bash
git clone https://github.com/whatthehyerll/2026-analytics-zoomcamp.git

cd "2026-analytics-zoomcamp/[2026]_Project_Attempt_02"

python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Run the pipeline

Download fresh data:

```bash
python run_pipeline.py --source download
```

Reuse locally cached data:

```bash
python run_pipeline.py --source file
```

### Run the daily backtest

```bash
python run_daily_backtest.py
```

The daily backtest generates strategy summaries, daily portfolio histories, trade logs and contribution plans in `outputs/`.

### Google Colab

The notebooks provide alternative ways to explore the project:

- `notebooks/all_in_one_colab.ipynb`
- `notebooks/main_workflow.ipynb`

---

## 12. Future Improvements

Potential extensions for further research include:

- Walk-forward model retraining instead of a single temporal split.
- Additional models such as Logistic Regression and XGBoost.
- Threshold sensitivity and alternative portfolio selection rules.
- EUR conversion using ECB exchange rates.
- Historical index constituents to quantify survivorship bias.
- Rolling investment start dates and multiple market-regime evaluations.
- A dashboard for portfolio allocation, performance and model monitoring.

---

**Development note:** AI assistance was used for code structure, debugging and review. Research design, data choices, implementation decisions and interpretation were reviewed and evaluated throughout the project.