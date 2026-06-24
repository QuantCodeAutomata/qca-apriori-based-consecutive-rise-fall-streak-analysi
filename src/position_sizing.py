"""
exp_2: Exponential Position Sizing Model.

Implements the break-even recurrence relation to derive relative position sizes,
fits an exponential model via OLS on log-transformed data, and computes normalized
capital allocations y_i that sum exactly to PRO (total capital).

# Custom — Context7 found no library equivalent for the break-even recurrence
# described in the paper (paper Eq. 6).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import linregress


# ---------------------------------------------------------------------------
# Break-even recurrence
# ---------------------------------------------------------------------------

def compute_position_sizes(
    u_n: int,
    M_u05: float,
    M_d01: float,
    a_pct: float = 0.01,
) -> np.ndarray:
    """Compute raw (unnormalized) position sizes via break-even recurrence.

    Recurrence (paper Eq. 6):
      p_n * M_u05 + sum_{k=1}^{n-1} [ p_k * M_d01^{n-k} ] = 0

    where:
      p_1 = 1  (initialization)
      r   = M_d01  (per-step fall loss rate, negative)

    This yields consecutive ratio ≈ |M_d01| / M_u05 (≈ 2 for gold/BTC),
    matching the paper's expected 1.5-3.0 growth rate per level.
    The (1 - a_pct) commission factors cancel symmetrically.

    Parameters
    ----------
    u_n   : int    Number of position levels (from streak analysis).
    M_u05 : float  Median daily gain on rising days (positive).
    M_d01 : float  10th percentile daily decline on falling days (negative).
    a_pct : float  Commission rate as decimal (e.g., 0.01 for 1%).

    Returns
    -------
    np.ndarray  Shape (u_n,) of raw position sizes p_1, …, p_{u_n}.
    """
    assert u_n >= 1, "u_n must be at least 1."
    assert M_u05 > 0, "M_u05 must be positive."
    assert M_d01 < 0, "M_d01 must be negative."

    # r = M_d01 (full fall-day loss rate per step, NOT divided by u_n).
    # Using r = M_d01/u_n would give p_2/p_1 = |M_d01|/(u_n*M_u05) < 1 for
    # typical gold/BTC params, producing a decreasing (wrong) sequence.
    # With r = M_d01, ratio ≈ |M_d01|/M_u05 (~2 for gold, ~2 for BTC),
    # which is in the expected 1.5-3.0 range (paper expected outcomes).
    r = M_d01  # full per-day loss rate (negative)

    positions = [1.0]  # p_1 = 1
    for n in range(2, u_n + 1):
        # p_n = -sum_{k=1}^{n-1} p_k * r^{n-k} / M_u05
        numerator = sum(positions[k - 1] * (r ** (n - k)) for k in range(1, n))
        p_n = -numerator / M_u05
        positions.append(p_n)

    positions_arr = np.array(positions, dtype=np.float64)

    # Validate: all positions must be positive
    assert np.all(positions_arr > 0), (
        f"Non-positive position size(s) detected: {positions_arr}"
    )

    return positions_arr


# ---------------------------------------------------------------------------
# Exponential fit via OLS
# ---------------------------------------------------------------------------

def fit_exponential(position_sizes: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Fit exponential model s_i = exp(alpha) * exp(beta * i) via OLS on log scale.

    Parameters
    ----------
    position_sizes : np.ndarray  Shape (u_n,) of raw position sizes.

    Returns
    -------
    s_i     : np.ndarray  Fitted exponential values, shape (u_n,).
    alpha   : float       OLS intercept (log-space).
    beta    : float       OLS slope (growth rate).
    r2      : float       R-squared of the log-linear fit.
    """
    u_n = len(position_sizes)
    levels = np.arange(1, u_n + 1, dtype=np.float64)
    log_p = np.log(position_sizes)

    # Degenerate case: single data point — OLS is undefined; return trivially.
    if u_n == 1:
        alpha = float(log_p[0])
        beta = 1.0
        return position_sizes.copy(), alpha, beta, 1.0

    slope, intercept, r_value, p_value, std_err = linregress(levels, log_p)

    s_i = np.exp(intercept + slope * levels)
    r2 = r_value ** 2

    return s_i, float(intercept), float(slope), float(r2)


# ---------------------------------------------------------------------------
# Normalize to capital PRO
# ---------------------------------------------------------------------------

def normalize_to_capital(s_i: np.ndarray, PRO: float) -> np.ndarray:
    """Normalize fitted position sizes to sum exactly to PRO.

    y_i = (PRO / sum(s_i)) * s_i

    Parameters
    ----------
    s_i : np.ndarray  Fitted exponential position sizes.
    PRO : float       Total capital to deploy.

    Returns
    -------
    np.ndarray  Normalized allocations y_i that sum to PRO.
    """
    S_total = np.sum(s_i)
    y_i = (PRO / S_total) * s_i

    # Validate sum
    assert abs(np.sum(y_i) - PRO) < 1e-6, (
        f"Allocation sum {np.sum(y_i)} != PRO {PRO}"
    )
    # Validate monotonicity
    assert np.all(np.diff(y_i) > 0), "y_i values must be monotonically increasing."

    return y_i


# ---------------------------------------------------------------------------
# Full position sizing pipeline
# ---------------------------------------------------------------------------

def compute_y_i(
    u_n: int,
    M_u05: float,
    M_d01: float,
    a_pct: float,
    PRO: float = 500.0,
) -> tuple[np.ndarray, dict]:
    """Compute normalized capital allocations y_i for u_n position levels.

    Parameters
    ----------
    u_n   : int    Number of position levels.
    M_u05 : float  Median daily gain on rising days (positive).
    M_d01 : float  10th percentile daily decline on falling days (negative).
    a_pct : float  Commission rate as decimal.
    PRO   : float  Total capital (default $500).

    Returns
    -------
    y_i        : np.ndarray  Normalized allocations, shape (u_n,).
    fit_params : dict        alpha, beta, r2, raw_positions.
    """
    raw_positions = compute_position_sizes(u_n, M_u05, M_d01, a_pct)
    s_i, alpha, beta, r2 = fit_exponential(raw_positions)
    y_i = normalize_to_capital(s_i, PRO)

    fit_params = {
        "alpha": alpha,
        "beta": beta,
        "r2": r2,
        "raw_positions": raw_positions,
        "s_i": s_i,
    }
    return y_i, fit_params


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def build_sizing_table(y_i: np.ndarray, asset_name: str = "asset") -> pd.DataFrame:
    """Build a position sizing summary table.

    Parameters
    ----------
    y_i        : np.ndarray  Normalized allocations, shape (u_n,).
    asset_name : str         Label for display.

    Returns
    -------
    pd.DataFrame  With columns: Level, Allocation_USD, Ratio.
    """
    levels = np.arange(1, len(y_i) + 1)
    ratios = np.concatenate([[np.nan], y_i[1:] / y_i[:-1]])

    df = pd.DataFrame({
        "Level": levels,
        f"Allocation_USD ({asset_name})": y_i,
        "Ratio y_{i+1}/y_i": ratios,
    })
    return df


# ---------------------------------------------------------------------------
# Sensitivity analysis helper
# ---------------------------------------------------------------------------

def sensitivity_analysis(
    u_n: int,
    M_u05: float,
    M_d01: float,
    commission_rates: list[float],
    PRO: float = 500.0,
    asset_name: str = "asset",
) -> pd.DataFrame:
    """Run position sizing for multiple commission rates.

    Parameters
    ----------
    u_n              : int         Number of position levels (fixed).
    M_u05            : float       Median gain (positive).
    M_d01            : float       10th-pct decline (negative).
    commission_rates : list[float] Commission rates as decimals.
    PRO              : float       Total capital.
    asset_name       : str         Label.

    Returns
    -------
    pd.DataFrame  Rows = commission rates, columns include y_i and ratio stats.
    """
    rows = []
    for a in commission_rates:
        y_i, params = compute_y_i(u_n, M_u05, M_d01, a, PRO)
        ratio = y_i[-1] / y_i[0] if y_i[0] > 0 else np.nan
        rows.append({
            "asset": asset_name,
            "commission_pct": round(a * 100, 2),
            "u_n": u_n,
            "alpha": params["alpha"],
            "beta": params["beta"],
            "r2": params["r2"],
            "y_1": y_i[0],
            f"y_{u_n}": y_i[-1],
            "ratio_max_min": ratio,
            "y_i": y_i.tolist(),
        })

    return pd.DataFrame(rows)
