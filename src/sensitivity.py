"""
exp_6: Transaction Fee Sensitivity Analysis.

Runs the complete trading simulation across multiple commission rates for
gold (0.2%–1.2%) and bitcoin (1.5%–3.5%) and quantifies how profitability
changes with transaction costs.

Replicates Figures 11 and 12 from the paper.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.position_sizing import compute_y_i
from src.trading_simulation import run_simulation


# Commission rate grids (as decimal fractions)
GOLD_COMMISSION_RATES = [0.002, 0.004, 0.006, 0.008, 0.010, 0.012]
BTC_COMMISSION_RATES = [0.015, 0.020, 0.025, 0.030, 0.035]


def run_sensitivity(
    asset_name: str,
    commission_rates: list[float],
    u_n: int,
    M_u05: float,
    M_d01: float,
    prices: pd.Series,
    predictions: pd.Series,
    var_series: pd.Series,
    initial_capital: float = 500.0,
    use_prediction_filter: bool = True,
) -> pd.DataFrame:
    """Run trading simulation for each commission rate.

    Parameters
    ----------
    asset_name        : str         'gold' or 'btc'.
    commission_rates  : list[float] Commission rates as decimals.
    u_n               : int         Number of position levels (fixed).
    M_u05             : float       Median gain (positive).
    M_d01             : float       10th-pct decline (negative).
    prices            : pd.Series   Test period prices.
    predictions       : pd.Series   Att-BiLSTM predictions aligned with prices.
    var_series        : pd.Series   Rolling VaR_95 aligned with prices.
    initial_capital   : float       Starting capital per run.
    use_prediction_filter: bool     Whether to apply prediction direction filter.

    Returns
    -------
    pd.DataFrame  One row per commission rate with performance metrics.
    """
    rows = []
    for a in commission_rates:
        print(f"  [{asset_name}] commission={a*100:.1f}%")
        # Recompute position sizing for this commission rate
        y_i, fit_params = compute_y_i(u_n, M_u05, M_d01, a, initial_capital)

        result = run_simulation(
            prices=prices,
            y_i=y_i,
            predictions=predictions,
            var_series=var_series,
            commission_rate=a,
            u_n=u_n,
            initial_capital=initial_capital,
            asset_name=asset_name,
            use_prediction_filter=use_prediction_filter,
            dynamic_sizing=True,
            hold_through_prediction=True,   # consistent with exp5 primary mode
            max_hold_days=30,
        )

        rows.append({
            "asset": asset_name,
            "commission_pct": round(a * 100, 2),
            "final_value": result["final_value"],
            "net_profit": result["net_profit"],
            "return_pct": result["total_return_pct"],
            "n_buy_trades": result["n_buy_trades"],
            "n_sell_trades": result["n_sell_trades"],
            "n_var_blocks": result["n_var_blocks"],
            "r2_fit": fit_params["r2"],
        })

    df = pd.DataFrame(rows)

    # Validate monotonicity: higher commission → lower or equal final value
    is_monotone = np.all(np.diff(df["final_value"].values) <= 1e-3)
    if not is_monotone:
        print(f"  WARNING [{asset_name}]: final values are not strictly monotone "
              "with commission — may indicate interaction effects.")

    return df


def find_breakeven_commission(
    sensitivity_df: pd.DataFrame,
    initial_capital: float = 500.0,
) -> float | None:
    """Find commission rate where net profit crosses zero via linear interpolation.

    Parameters
    ----------
    sensitivity_df : pd.DataFrame  Output of run_sensitivity().
    initial_capital: float         Initial capital (used as break-even reference).

    Returns
    -------
    float | None  Estimated break-even commission rate (%), or None if never crossed.
    """
    df = sensitivity_df.sort_values("commission_pct").copy()
    profits = df["net_profit"].values
    rates = df["commission_pct"].values

    for i in range(len(profits) - 1):
        if profits[i] >= 0 and profits[i + 1] < 0:
            # Linear interpolation
            r0, r1 = rates[i], rates[i + 1]
            p0, p1 = profits[i], profits[i + 1]
            breakeven = r0 + (r1 - r0) * (-p0 / (p1 - p0))
            return float(breakeven)

    if all(profits < 0):
        return float(rates[0])  # already unprofitable at lowest rate
    return None  # always profitable in tested range


def compute_elasticity(sensitivity_df: pd.DataFrame) -> float:
    """Compute mean absolute profit reduction per 1% commission increase.

    Parameters
    ----------
    sensitivity_df : pd.DataFrame  Output of run_sensitivity().

    Returns
    -------
    float  Mean |d(profit)/d(commission_pct)| in USD per 1%.
    """
    df = sensitivity_df.sort_values("commission_pct").copy()
    profits = df["net_profit"].values
    rates = df["commission_pct"].values

    if len(rates) < 2:
        return 0.0

    deltas = np.abs(np.diff(profits) / np.diff(rates))
    return float(np.mean(deltas))
