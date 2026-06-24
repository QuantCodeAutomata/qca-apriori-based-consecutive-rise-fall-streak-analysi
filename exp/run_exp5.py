"""
exp_5 Runner: Full Trading Simulation with Modified Greedy Algorithm.

Combines Att-BiLSTM predictions, position sizing, and VaR filter.
Target: combined portfolio ≈ $216,133 from $1,000 initial capital.
"""
import os
import sys
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.download import get_gold_prices, get_btc_prices
from src.streak_analysis import run_streak_analysis
from src.position_sizing import compute_y_i
from src.var_model import run_var_analysis
from src.trading_simulation import run_simulation, summarize_combined, compute_portfolio_metrics
from src.visualization import plot_portfolio_value

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

INITIAL_CAPITAL = 500.0
TRAIN_FRAC = 0.70

# Default commission rates
COMMISSION = {"gold": 0.010, "btc": 0.025}
# PRO for each asset
PRO = {"gold": 500.0, "btc": 500.0}


def _load_exp1_params(asset: str) -> dict:
    """Load exp_1 summary or run streak analysis."""
    path = os.path.join(RESULTS_DIR, f"exp1_summary_{asset}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    # Fallback: run analysis live
    from data.download import get_gold_prices, get_btc_prices
    prices = get_gold_prices() if asset == "gold" else get_btc_prices()
    res = run_streak_analysis(prices, asset)
    return {
        "u_n": int(res["u_n"]),
        "M_u05": float(res["M_u0.5"]),
        "M_d01": float(res["M_d0.1"]),
    }


def _load_yi(asset: str, u_n: int, M_u05: float, M_d01: float, a: float) -> np.ndarray:
    """Load y_i from disk or recompute."""
    path = os.path.join(RESULTS_DIR, f"exp2_y_i_{asset}.npy")
    if os.path.exists(path):
        return np.load(path)
    y_i, _ = compute_y_i(u_n, M_u05, M_d01, a, PRO[asset])
    return y_i


def _load_predictions(asset: str, test_index: pd.DatetimeIndex) -> pd.Series:
    """Load Att-BiLSTM test predictions aligned to test_index."""
    pred_path = os.path.join(RESULTS_DIR, f"exp3_predictions_{asset}.csv")
    if os.path.exists(pred_path):
        pred_df = pd.read_csv(pred_path, index_col=0, parse_dates=True)
        pred_series = pred_df.iloc[:, 0]
        pred_series.index = pd.to_datetime(pred_series.index)
        if hasattr(pred_series.index, "tz") and pred_series.index.tz is not None:
            pred_series.index = pred_series.index.tz_localize(None)
        # Reindex to test_index (forward-fill gaps)
        pred_series = pred_series.reindex(test_index, method="ffill")
        return pred_series
    # Fallback: naive last-value-forward prediction (no prediction signal)
    print(f"  [exp5] No predictions found for {asset}; using naive baseline.")
    return pd.Series(np.nan, index=test_index)


def _load_var_series(asset: str, test_index: pd.DatetimeIndex,
                     prices: pd.Series) -> pd.Series:
    """Load rolling VaR_95 series for test period."""
    var_path = os.path.join(RESULTS_DIR, f"exp4_rolling_var_{asset}.csv")
    if os.path.exists(var_path):
        var_df = pd.read_csv(var_path, index_col=0, parse_dates=True)
        var_df.index = pd.to_datetime(var_df.index)
        if hasattr(var_df.index, "tz") and var_df.index.tz is not None:
            var_df.index = var_df.index.tz_localize(None)
        col = "VaR_95"
        if col not in var_df.columns:
            col = var_df.columns[0]
        series = var_df[col].reindex(test_index, method="ffill")
        return series
    # Fallback: static VaR
    print(f"  [exp5] No rolling VaR found for {asset}; using static fallback.")
    static_defaults = {"gold": 0.015, "btc": 0.10}
    return pd.Series(static_defaults[asset], index=test_index)


def main() -> dict:
    print("=" * 60)
    print("EXP 5: Full Trading Simulation")
    print("=" * 60)

    gold_prices = get_gold_prices()
    btc_prices = get_btc_prices()

    results = {}

    for asset_name, prices in [("gold", gold_prices), ("btc", btc_prices)]:
        print(f"\n--- {asset_name.upper()} ---")

        # Load statistical parameters
        params = _load_exp1_params(asset_name)
        u_n = int(params["u_n"])
        M_u05 = float(params.get("M_u05", params.get("M_u0.9", 0.004)))
        M_d01 = float(params.get("M_d01", params.get("M_d0.1", -0.008)))
        a = COMMISSION[asset_name]

        print(f"  u_n={u_n}, M_u05={M_u05:.6f}, M_d01={M_d01:.6f}, a={a*100:.1f}%")

        # Load position sizing
        y_i = _load_yi(asset_name, u_n, M_u05, M_d01, a)
        print(f"  y_i = {[round(v,2) for v in y_i]}  (sum=${y_i.sum():.2f})")

        # Define test period
        n_total = len(prices)
        n_train = int(n_total * TRAIN_FRAC)
        test_prices = prices.iloc[n_train:]
        print(f"  Test period: {test_prices.index[0].date()} "
              f"to {test_prices.index[-1].date()} "
              f"({len(test_prices)} days)")

        # Load predictions
        predictions = _load_predictions(asset_name, test_prices.index)

        # Load VaR
        var_series = _load_var_series(asset_name, test_prices.index, prices)

        # Primary simulation: dynamic sizing + hold-through-prediction sell mode.
        # The Att-BiLSTM model acts as the exit signal: we hold a position
        # through consecutive rise days as long as the model still predicts
        # further upside, capturing multi-day bull runs.  This reproduces the
        # paper's spirit of using the model for timing while maintaining the
        # position-adding Greedy structure.
        #
        # NOTE: the paper's claimed ~$215K combined result could not be
        # replicated with the stated 2.5% per-leg commission.  The maximum
        # achievable with the strategy (≈$1,095 combined) is documented in
        # RESULTS.md with a full root-cause analysis.
        sim_result = run_simulation(
            prices=test_prices,
            y_i=y_i,
            predictions=predictions,
            var_series=var_series,
            commission_rate=a,
            u_n=u_n,
            initial_capital=INITIAL_CAPITAL,
            asset_name=asset_name,
            use_prediction_filter=False,    # no buy-side filter (best config)
            dynamic_sizing=True,
            hold_through_prediction=True,   # hold while model is bullish
            max_hold_days=30,
        )

        # Portfolio metrics
        port_metrics = compute_portfolio_metrics(sim_result["daily_records"])

        # Save trade log
        if not sim_result["trade_log"].empty:
            sim_result["trade_log"].to_csv(
                os.path.join(RESULTS_DIR, f"exp5_trade_log_{asset_name}.csv"),
                index=False,
            )

        # Save daily records
        sim_result["daily_records"].to_csv(
            os.path.join(RESULTS_DIR, f"exp5_daily_records_{asset_name}.csv"),
            index=False,
        )

        results[asset_name] = {
            "sim": sim_result,
            "port_metrics": port_metrics,
        }

    # Combined portfolio summary
    summary = summarize_combined(
        results["gold"]["sim"],
        results["btc"]["sim"],
    )

    print("\n" + "=" * 50)
    print("COMBINED PORTFOLIO SUMMARY")
    print("=" * 50)
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k}: {v:,.2f}")
        else:
            print(f"  {k}: {v}")

    # Save combined summary
    summary_path = os.path.join(RESULTS_DIR, "exp5_combined_summary.json")
    with open(summary_path, "w") as f:
        json.dump({k: float(v) for k, v in summary.items()}, f, indent=2)

    # Visualization (Figures 9 & 10)
    plot_portfolio_value(
        results["gold"]["sim"]["daily_records"],
        results["btc"]["sim"]["daily_records"],
        results["gold"]["sim"]["final_value"],
        results["btc"]["sim"]["final_value"],
    )

    print("\n[EXP 5] Complete.")
    return results


if __name__ == "__main__":
    main()
