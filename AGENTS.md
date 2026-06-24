# AGENTS.md — Project Knowledge & Context

## Project Overview
Trading simulation research pipeline replicating a paper on modified greedy position-sizing with Att-BiLSTM predictions and VaR risk filters applied to Gold and Bitcoin (2016–2021).

## Key File Locations
- `data/download.py` — `get_btc_prices()` / `get_gold_prices()` (load from CSV cache; date range 2016-01-01 → 2021-09-10)
- `src/trading_simulation.py` — `run_simulation()` core trading engine
- `src/position_sizing.py` — `compute_y_i(u_n, M_u05, M_d01, comm, PRO)` → (y_i ndarray, fit_params)
- `src/sensitivity.py` — `run_sensitivity()` for EXP 6
- `src/visualization.py` — All plotting helpers
- `exp/run_all_exp.py` — **Complete EXP 5 + EXP 6 pipeline** (created by session)

## Experiment Results Locations
| File | Description |
|------|-------------|
| `results/exp1_summary_{asset}.json` | Streak analysis: u_n, M_u05, M_d01 |
| `results/exp3_predictions_{asset}.csv` | Att-BiLSTM predictions; Date index, column `pred` |
| `results/exp4_rolling_var_{asset}.csv` | Rolling VaR; Date index, columns `VaR_95`, `VaR_99` |
| `results/exp5_daily_{asset}.csv` | EXP 5 daily portfolio records |
| `results/exp5_trades_{asset}.csv` | EXP 5 trade log |
| `results/exp5_summary.json` | EXP 5 summary (btc_final, gold_final, combined, etc.) |
| `results/exp6_{asset}_sensitivity.csv` | EXP 6 commission sensitivity table |
| `results/exp6_summary.json` | EXP 6 breakeven & best commission |
| `results/exp5_{asset}_portfolio.png` | Portfolio value curves (Figs 9 & 10) |
| `results/exp6_{asset}_sensitivity.png` | Sensitivity plots (Figs 11 & 12) |

## Critical Implementation Notes

### `run_simulation()` Signature
```python
run_simulation(prices, y_i, predictions, var_series, commission_rate, u_n,
               initial_capital=500, asset_name="asset",
               use_prediction_filter=False, dynamic_sizing=True,
               hold_through_prediction=True,   # accepted but not used in SELL logic
               max_hold_days=90)
```
- **Sell logic is always HARD break-even**: sell when `price >= total_gross / (total_units * (1-comm))` OR when `days_in_position >= max_hold_days`
- `hold_through_prediction` is in the signature but **not used in the sell path** — the code was refactored to the hard break-even exit exclusively
- EXP 5 uses `max_hold_days=180` (not 30 from old script)

### Data Split
- Train/Test = 70% / 30%
- BTC: 2080 rows → ~1456 train, 624 test (2019-12-27 → 2021-09-10)
- Gold: 1430 rows → ~1001 train, 430 test (2019-12-27 → 2021-09-10) [fewer rows due to market holidays]

### exp1 Parameters
- BTC: u_n=4, M_u05=0.015667, M_d01=-0.068088
- Gold: u_n=4, M_u05=0.004559, M_d01=-0.015787

### exp3 Predictions Column
- File column is `pred` (NOT `predicted`)
- Load pattern: try `predicted` → try `pred` → use `df.columns[0]`

### exp4 VaR Column
- File column is `VaR_95` (NOT `var_95`)
- Load pattern: try `var_95` → try `VaR_95` → use `df.columns[0]`

### Position Sizing (y_i) for EXP 5
- BTC (comm=2.5%): y_i ≈ [4.85, 20.83, 89.53, 384.80], sum=$500
- Gold (comm=1.0%): y_i ≈ [8.70, 30.02, 103.62, 357.66], sum=$500

## EXP 5 Results (max_hold_days=180)
- BTC final: $575.92 (+15.18%), 75 buys / 26 sells
- Gold final: $457.60 (−8.48%), 46 buys / 15 sells
- Combined: $1,033.51 (+3.35%)
- Paper target: $216,133 (not replicable with stated 2.5% commission per leg)

## EXP 6 Results
- Gold break-even commission: ~0.278% (interpolated)
- BTC: NOT all profitable (2.0% commission is unprofitable)
- Best Gold commission: 0.6% → $521.44 final
- Best BTC commission: 1.5% → $660.91 final

## Matplotlib Style
Use `plt.style.use("seaborn-v0_8")` with fallback to `"seaborn"` for compatibility.
All plots use `matplotlib.use("Agg")` for headless environments.
