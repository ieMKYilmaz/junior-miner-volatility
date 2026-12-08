# Can Machine Learning Beat GARCH? Forecasting Junior Gold Miner Volatility

AI for Finance capstone, Type A. Mutlu, class MiF A-1, December 2026.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ieMKYilmaz/junior-miner-volatility/blob/main/junior_miner_volatility.ipynb)

## The question
Can a machine-learning model (LightGBM gradient boosting, or a small LSTM neural network) forecast next week's volatility of junior gold miners (GDXJ) better than GARCH?

Three smaller questions:
1. Do gold, silver and copper volatility help the forecast?
2. Do the metals help only in calm markets, or only in stormy ones?
3. Is the answer different for senior gold miners (GDX)?

Money test: does a better forecast help a volatility-targeted portfolio lose less in crashes, after trading costs? Copper miners (COPX) are a brief extra check.

## How to reproduce every number in the paper
1. Click the **Open in Colab** button above. No login is needed to view; to run, Colab asks for any Google account.
2. Click **Runtime → Run all**. A full run takes about 20 to 30 minutes.
3. The notebook reads the frozen data file `data/prices.csv` directly from this repository, so the results do not change if Yahoo Finance later revises its history.
4. Every table is saved to `results/*.csv` and every chart to `results/*.png`. The copies in this repository's `results/` folder come from the final run used for the paper.

To run locally instead: `pip install -r requirements.txt`, then open `junior_miner_volatility.ipynb` in Jupyter from this folder and run all cells.

## Data
| Ticker | What it is |
|---|---|
| GDXJ | VanEck Junior Gold Miners ETF (main target) |
| GDX | VanEck Gold Miners ETF (senior miners, Question 3) |
| COPX | Global X Copper Miners ETF (extra check) |
| GC=F, SI=F, HG=F | Gold, silver and copper futures |
| ^VIX | CBOE volatility index |
| ^IRX | 13-week US T-bill rate (cash return) |

Source: Yahoo Finance via `yfinance`, adjusted daily closes, June 2010 to November 2026, frozen in `data/prices.csv`. Analysis sample starts January 2011; the out-of-sample test runs from January 2016.

## Method in short
- **Target:** log realized volatility over the next 5 trading days.
- **Walk-forward test:** expanding window, refit every 63 trading days, 5-day embargo, so no future data leaks into any forecast.
- **Classic benchmarks:** historical mean, no-change, EWMA, GARCH(1,1), GJR-GARCH with t errors, HAR, HAR-X.
- **AI models:** LightGBM with own-history clues and with metal clues added (settings chosen by 5-fold time-series cross-validation on 2011 to 2015 only), and a small LSTM.
- **Evaluation:** QLIKE loss, out-of-sample R², Diebold-Mariano tests with Holm correction for the metal tests; calm vs stormy regimes from a Markov switching model.
- **Portfolio:** volatility targeting, Sharpe ratio after 10 bp costs, maximum drawdown, turnover, losses in the worst crashes, bootstrap tests of Sharpe differences, Value-at-Risk backtest.
- **Robustness:** sub-periods, cost levels, 5-year rolling window, GDX and COPX.

## What is in this repository
| Path | What it is |
|---|---|
| `junior_miner_volatility.ipynb` | The full analysis, runs top to bottom |
| `data/prices.csv` | Frozen price data used for every result |
| `results/` | All tables (.csv) and charts (.png) from the final run |
| `requirements.txt` | Python packages needed |

Key result files: `gdxj_forecast_errors.csv` and `main_question_ai_vs_classic.csv` (main question), `all_metal_tests_holm.csv` (Question 1), `gdxj_metal_tests_by_regime.csv` (Question 2), `junior_vs_senior_metal_test.csv` and `fund_comparison.csv` (Question 3), `gdxj_portfolio.csv`, `gdxj_crash_losses.csv` and `gdxj_wealth_and_drawdown.png` (money test).

## Use of generative AI
Claude (Anthropic) was used to help write and comment the code in this notebook, and to check the project against the course guidelines. I ran every cell myself, checked the results, and I am responsible for all code, numbers and interpretations. The full disclosure is in the paper.
