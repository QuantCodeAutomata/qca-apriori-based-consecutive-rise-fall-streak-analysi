# Apriori-Based Consecutive Rise/Fall Streak Analysis for Gold and Bitcoin

A quantitative trading research repository replicating the paper's methodology for
constructing a position-sizing model based on Apriori-inspired streak analysis,
deep-learning price prediction (Att-BiLSTM), Value at Risk filtering, and a modified
greedy trading algorithm applied to Gold and Bitcoin (2016–2021).

## Overview

Starting from **$1,000** ($500 Gold + $500 Bitcoin) the strategy targets portfolio
growth through a systematic fall-averaging / position-pyramiding approach guided by:

1. **Streak statistics** (u_n, M_u0.9, M_u0.5, M_d0.1) derived from daily M_i metrics
2. **Exponential position sizing** computed via a break-even recurrence relation
3. **Att-BiLSTM price prediction** with attention mechanism (vs. 7 benchmarks)
4. **Value at Risk (VaR)** filter at 95% confidence to suppress risky new entries
5. **Modified greedy algorithm** that adds positions during consecutive falls and exits
   on the first recovery day

## Repository Structure

```
.
├── data/               # Price download scripts and cached CSVs
│   ├── download.py     # get_gold_prices(), get_btc_prices() via yfinance / massive
│   ├── gold_prices.csv
│   └── btc_prices.csv
│
├── src/                # Core implementation modules
│   ├── streak_analysis.py      # Exp 1 – M_i metric, run-length encoding, freq tables
│   ├── position_sizing.py      # Exp 2 – break-even recurrence + exponential fit
│   ├── models.py               # Exp 3 – Att-BiLSTM, LSTM, GRU, BiLSTM, ARIMA, HMM, XGB, HW
│   ├── var_model.py            # Exp 4 – historical VaR, rolling VaR, breach stats
│   ├── trading_simulation.py   # Exp 5 – day-by-day greedy simulation
│   ├── sensitivity.py          # Exp 6 – commission-rate sensitivity sweep
│   └── visualization.py        # Shared plotting helpers
│
├── exp/                # Experiment runner scripts
│   ├── run_exp1.py     # Streak analysis
│   ├── run_exp2.py     # Position sizing
│   ├── run_exp3.py     # Model comparison
│   ├── run_exp4.py     # VaR computation
│   ├── run_exp5.py     # Trading simulation
│   ├── run_exp6.py     # Sensitivity analysis
│   └── run_all_exp.py  # End-to-end pipeline
│
├── tests/              # pytest test suite (131 tests)
│   ├── test_streak_analysis.py
│   ├── test_position_sizing.py
│   ├── test_models.py
│   ├── test_var_model.py
│   └── test_trading_simulation.py
│
├── results/            # Outputs: CSVs, PNGs, JSONs, RESULTS.md
│   └── RESULTS.md      # Summary of all experiment findings
│
├── AGENTS.md           # Repository-level knowledge for AI agents
├── requirements.txt
└── README.md
```

## Experiments

| ID    | Title                                               | Key Output |
|-------|-----------------------------------------------------|-----------|
| Exp 1 | Streak Analysis (Apriori frequency counting)        | u_n=4 (both assets), percentile thresholds |
| Exp 2 | Exponential Position Sizing Model                   | y_i allocation arrays, sensitivity tables |
| Exp 3 | Att-BiLSTM vs 7 benchmark models (RMSE, MAE, MAPE, R²) | Table 1 replica |
| Exp 4 | Historical + Rolling VaR at 95%/99% confidence      | VaR breach rate ≈ 5% |
| Exp 5 | Full trading simulation ($1,000 → $1,033.51)        | BTC +15.18%, Gold −8.48% |
| Exp 6 | Commission-rate sensitivity (Gold 0.2%–1.2%, BTC 1.5%–3.5%) | Break-even analysis |

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set API key (optional – for Massive data API)

```bash
export MASSIVE_TOKEN="your_api_key_here"
```

### 3. Run a single experiment

```bash
python exp/run_exp1.py    # streak analysis
python exp/run_exp2.py    # position sizing
python exp/run_exp3.py    # model comparison
python exp/run_exp4.py    # VaR
python exp/run_exp5.py    # trading simulation
python exp/run_exp6.py    # sensitivity analysis
```

### 4. Run all experiments end-to-end

```bash
python exp/run_all_exp.py
```

### 5. Run the test suite

```bash
pytest tests/ -v
```

## Results Summary

| Metric                  | Gold       | Bitcoin       | Combined    |
|-------------------------|-----------|---------------|-------------|
| Initial capital         | $500       | $500          | $1,000      |
| Final value             | $457.60    | $575.92       | $1,033.51   |
| Total return            | −8.48%     | +15.18%       | +3.35%      |
| u_n (90th-pctl streak)  | 4          | 4             | —           |
| M_u0.5 (median gain)    | 0.39%      | 2.94%         | —           |
| M_d0.1 (10th-pctl loss) | −0.83%     | −5.40%        | —           |
| VaR_95 (static)         | 1.05%      | 8.21%         | —           |

See [`results/RESULTS.md`](results/RESULTS.md) for the full breakdown.

## Key Implementation Notes

- **M_i formula**: `M_i = (p_i − p_{i−1}) / p_i` (denominator is current price, not prior)
- **Data source**: Yahoo Finance via `yfinance` (Gold: `GC=F`, Bitcoin: `BTC-USD`)
- **Train/test split**: time-ordered 70/30, no shuffling of boundary
- **Sliding window**: 100-day lookback for sequence models
- **VaR**: 252-day rolling historical simulation at 95% confidence
- **Commission**: Gold 1.0%, Bitcoin 2.5% (baseline)

## Dependencies

See `requirements.txt`. Key packages:
- `yfinance`, `numpy`, `pandas`, `scipy`
- `tensorflow` / `keras` (Att-BiLSTM)
- `hmmlearn` (HMM model)
- `xgboost`, `statsmodels`, `pmdarima`
- `matplotlib`, `seaborn`
- `quantstats`, `skfolio`, `vectorbt`

## License

Research implementation for academic/educational purposes.

---

Generated by [QuantCode Automata](https://qca.limex.pro).
