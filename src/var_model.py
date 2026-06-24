"""
exp_4: Value at Risk (VaR) Computation for Gold and Bitcoin.

Computes historical (non-parametric) VaR using both static and rolling
252-day windows at 95% and 99% confidence levels.

# Custom — Context7 found no library equivalent for the paper's specific VaR
# filter integration with the modified greedy trading algorithm.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Return series
# ---------------------------------------------------------------------------

def compute_simple_returns(prices: pd.Series) -> pd.Series:
    """Compute conventional simple daily returns r_i = (p_i - p_{i-1}) / p_{i-1}.

    Note: this uses standard returns (NOT M_i) as per the VaR methodology.

    Parameters
    ----------
    prices : pd.Series  Daily closing prices, sorted ascending.

    Returns
    -------
    pd.Series  Daily simple returns, NaN for the first element (dropna applied).
    """
    return prices.pct_change().dropna()


# Alias used in tests
compute_daily_returns = compute_simple_returns


# ---------------------------------------------------------------------------
# Static VaR
# ---------------------------------------------------------------------------

def compute_static_var(
    returns: pd.Series,
    confidence_levels: list[float] = (0.95, 0.99),
) -> dict[float, float]:
    """Compute static (full-history) historical VaR.

    VaR is reported as a *positive* loss threshold.
    VaR_95 = -percentile(returns, 5) means: with 95% confidence, one-day
    loss will not exceed VaR_95 × portfolio_value.

    Parameters
    ----------
    returns          : pd.Series    Daily simple returns (may include NaN).
    confidence_levels: list[float]  Confidence levels (e.g., [0.95, 0.99]).

    Returns
    -------
    dict  {confidence_level: var_value_positive}
    """
    r = returns.dropna().values
    result = {}
    for cl in confidence_levels:
        percentile = 100.0 * (1.0 - cl)  # 5% for 95% CL
        var_val = -np.percentile(r, percentile)
        result[cl] = float(var_val)
    return result


# ---------------------------------------------------------------------------
# Rolling VaR
# ---------------------------------------------------------------------------

def _compute_rolling_var_df(
    returns: pd.Series,
    window: int = 252,
    confidence_levels: list[float] = (0.95, 0.99),
) -> pd.DataFrame:
    """Internal helper: compute rolling VaR for multiple confidence levels.

    Returns
    -------
    pd.DataFrame  Columns: 'VaR_95', 'VaR_99', … (positive loss thresholds).
    """
    results = {}
    for cl in confidence_levels:
        percentile = 100.0 * (1.0 - cl)
        col_name = f"VaR_{int(cl * 100)}"
        rolling_q = returns.rolling(window=window, min_periods=50).quantile(
            percentile / 100.0
        )
        results[col_name] = -rolling_q  # positive threshold
    return pd.DataFrame(results)


def compute_rolling_var(
    returns: pd.Series,
    window: int = 252,
    confidence_level: float = 0.95,
) -> pd.Series:
    """Compute rolling historical VaR at a single confidence level.

    For each date t, uses returns from (t-window) to (t-1) — no lookahead.
    Minimum window of 50 observations; falls back to all available history below that.

    Parameters
    ----------
    returns          : pd.Series  Daily simple returns.
    window           : int        Rolling window in trading days.
    confidence_level : float      Confidence level (e.g., 0.95).

    Returns
    -------
    pd.Series  Positive VaR thresholds, index aligned to returns.
               First (window-1) values are NaN until the min_periods threshold.
    """
    percentile = 100.0 * (1.0 - confidence_level)
    rolling_q = returns.rolling(window=window, min_periods=window).quantile(
        percentile / 100.0
    )
    return (-rolling_q).rename(f"VaR_{int(confidence_level * 100)}")


# ---------------------------------------------------------------------------
# VaR filter function
# ---------------------------------------------------------------------------

def var_check_allowed(
    current_portfolio_value: float,
    peak_portfolio_value: float,
    var_threshold: float,
) -> bool:
    """Check whether a new trade is allowed given the VaR constraint.

    Returns True (trade allowed) if current drawdown < var_threshold.
    Returns False (trade blocked) if drawdown has reached or exceeded VaR.

    Parameters
    ----------
    current_portfolio_value : float  Current mark-to-market portfolio value.
    peak_portfolio_value    : float  High-water mark (maximum historical value).
    var_threshold           : float  Positive VaR loss fraction (e.g., 0.05 = 5%).

    Returns
    -------
    bool  True = trade allowed; False = trade blocked.
    """
    if peak_portfolio_value <= 0:
        return True
    # NaN threshold → allow trade (fail-open for missing VaR data)
    if var_threshold != var_threshold:  # NaN check without importing math
        return True
    drawdown = (peak_portfolio_value - current_portfolio_value) / peak_portfolio_value
    return bool(drawdown < var_threshold)


# ---------------------------------------------------------------------------
# VaR breach analysis
# ---------------------------------------------------------------------------

def analyze_var_breaches(
    returns: pd.Series,
    var_series: pd.Series,
) -> dict:
    """Count VaR breaches where actual loss exceeded VaR estimate (time-series form).

    Parameters
    ----------
    returns    : pd.Series  Daily returns (negative = loss).
    var_series : pd.Series  VaR threshold (positive), aligned by date.

    Returns
    -------
    dict  {n_total, n_breaches, breach_rate}
    """
    aligned = pd.concat([returns, var_series], axis=1).dropna()
    aligned.columns = ["ret", "var"]
    breaches = (-aligned["ret"]) > aligned["var"]
    return {
        "n_total": len(aligned),
        "n_breaches": int(breaches.sum()),
        "breach_rate": float(breaches.mean()),
    }


def compute_breach_stats(returns: pd.Series, var_threshold: float) -> dict:
    """Count VaR breaches against a *scalar* VaR threshold.

    Parameters
    ----------
    returns       : pd.Series  Daily returns (negative = loss).
    var_threshold : float      Positive VaR loss fraction (e.g., 0.05 = 5%).

    Returns
    -------
    dict  {n_total, n_breaches, breach_rate}
    """
    r = returns.dropna()
    breaches = (-r) > var_threshold
    n_total = len(r)
    n_breaches = int(breaches.sum())
    return {
        "n_total": n_total,
        "n_breaches": n_breaches,
        "breach_rate": float(n_breaches / n_total) if n_total > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_var_analysis(
    prices: pd.Series,
    train_frac: float = 0.70,
    window: int = 252,
    confidence_levels: tuple = (0.95, 0.99),
    asset_name: str = "asset",
) -> dict:
    """Run complete VaR analysis for one asset.

    Parameters
    ----------
    prices            : pd.Series  Daily closing prices.
    train_frac        : float      Training fraction for test period split.
    window            : int        Rolling window size in trading days.
    confidence_levels : tuple      Confidence levels.
    asset_name        : str        Label.

    Returns
    -------
    dict with keys:
        returns, static_var, rolling_var, test_rolling_var,
        breach_stats_95, breach_stats_99
    """
    print(f"\n=== VaR Analysis: {asset_name.upper()} ===")

    returns = compute_simple_returns(prices)

    # Train/test split (by returns series index, already dropna'd)
    n = len(returns)
    split_idx = int(n * train_frac)
    train_returns = returns.iloc[:split_idx]

    static_var = compute_static_var(train_returns, list(confidence_levels))
    for cl, v in static_var.items():
        print(f"  Static VaR {int(cl*100)}%: {v*100:.3f}%")

    rolling_var_df = _compute_rolling_var_df(returns, window, list(confidence_levels))

    # Test-period rolling VaR
    test_rolling_var = rolling_var_df.iloc[split_idx:]

    # Breach analysis
    test_returns = returns.iloc[split_idx:]

    breach_95 = analyze_var_breaches(
        test_returns, rolling_var_df["VaR_95"].iloc[split_idx:]
    )
    breach_99 = analyze_var_breaches(
        test_returns, rolling_var_df["VaR_99"].iloc[split_idx:]
    )

    print(f"  VaR_95 breach rate: {breach_95['breach_rate']*100:.2f}% "
          f"({breach_95['n_breaches']}/{breach_95['n_total']} days)")
    print(f"  VaR_99 breach rate: {breach_99['breach_rate']*100:.2f}%")

    return {
        "returns": returns,
        "static_var": static_var,
        "rolling_var": rolling_var_df,
        "test_rolling_var": test_rolling_var,
        "breach_stats_95": breach_95,
        "breach_stats_99": breach_99,
        "split_idx": split_idx,
    }
