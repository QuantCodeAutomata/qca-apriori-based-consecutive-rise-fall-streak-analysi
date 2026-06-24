"""
exp_1: Apriori-Based Consecutive Rise/Fall Streak Analysis.

Computes the custom M_i metric, identifies consecutive run streaks,
applies Apriori-inspired frequency counting, determines u_n (90th-percentile
streak length), and computes M_u0.9, M_u0.5, M_d0.1 percentile thresholds.

# Custom — Context7 found no library equivalent for the M_i definition and streak analysis.
"""
from __future__ import annotations

from collections import Counter
from itertools import groupby

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# M_i metric
# ---------------------------------------------------------------------------

def compute_mi(prices: pd.Series) -> pd.Series:
    """Compute custom daily price-change metric M_i = (p_i - p_{i-1}) / p_i.

    Note: denominator is *current* price p_i (not the previous price).

    Parameters
    ----------
    prices : pd.Series  Daily closing prices, sorted ascending by date.

    Returns
    -------
    pd.Series  M_i values (NaN for the first observation).
    """
    # (p_i - p_{i-1}) / p_i  =  diff(p) / p
    mi = prices.diff() / prices
    return mi  # first element is NaN


# ---------------------------------------------------------------------------
# Direction labelling
# ---------------------------------------------------------------------------

def label_direction(mi: pd.Series) -> pd.Series:
    """Label each M_i value as +1 (RISE) or -1 (FALL).

    If M_i == 0 exactly, label as +1 (RISE) per implementation notes.
    First observation (NaN) is dropped.

    Parameters
    ----------
    mi : pd.Series  M_i series (may contain leading NaN).

    Returns
    -------
    pd.Series  Direction series with values +1 / -1.
    """
    mi = mi.dropna()
    direction = np.where(mi >= 0, 1, -1)
    return pd.Series(direction, index=mi.index, name="direction")


# ---------------------------------------------------------------------------
# Run-length encoding (streak detection)
# ---------------------------------------------------------------------------

def identify_streaks(direction: pd.Series) -> tuple[list[int], list[int]]:
    """Identify consecutive rise and fall streaks via run-length encoding.

    Parameters
    ----------
    direction : pd.Series  Series of +1 / -1 values.

    Returns
    -------
    rise_lengths : list[int]  Lengths of all consecutive RISE streaks.
    fall_lengths : list[int]  Lengths of all consecutive FALL streaks.
    """
    rise_lengths: list[int] = []
    fall_lengths: list[int] = []

    for key, group in groupby(direction):
        length = sum(1 for _ in group)
        if key == 1:
            rise_lengths.append(length)
        else:
            fall_lengths.append(length)

    return rise_lengths, fall_lengths


# ---------------------------------------------------------------------------
# Apriori-inspired frequency counting
# ---------------------------------------------------------------------------

def build_freq_table(streak_lengths: list[int]) -> pd.DataFrame:
    """Build frequency distribution table for streak lengths.

    Returns a DataFrame with columns:
    streak_length, count, frequency, cumulative_frequency

    Parameters
    ----------
    streak_lengths : list[int]  List of streak lengths (one per streak event).

    Returns
    -------
    pd.DataFrame
    """
    if not streak_lengths:
        return pd.DataFrame(columns=["streak_length", "count", "frequency",
                                     "cumulative_frequency"])

    counts = Counter(streak_lengths)
    total = len(streak_lengths)
    j_max = max(counts.keys())

    rows = []
    for j in range(1, j_max + 1):
        cnt = counts.get(j, 0)
        rows.append({"streak_length": j, "count": cnt,
                     "frequency": cnt / total})

    df = pd.DataFrame(rows)
    df["cumulative_frequency"] = df["frequency"].cumsum()
    return df


# ---------------------------------------------------------------------------
# Determine u_n
# ---------------------------------------------------------------------------

def determine_un(freq_table: pd.DataFrame, threshold: float = 0.90) -> int:
    """Find the smallest streak length j whose cumulative frequency >= threshold.

    This is u_n: the 90th-percentile streak length.

    Parameters
    ----------
    freq_table : pd.DataFrame  Output of build_freq_table().
    threshold  : float         Cumulative frequency threshold (default 0.90).

    Returns
    -------
    int  u_n value (minimum 1).
    """
    if freq_table.empty:
        return 1

    candidates = freq_table[freq_table["cumulative_frequency"] >= threshold]
    if candidates.empty:
        return int(freq_table["streak_length"].max())

    return int(candidates.iloc[0]["streak_length"])


# ---------------------------------------------------------------------------
# Percentile thresholds
# ---------------------------------------------------------------------------

def compute_percentile_thresholds(mi: pd.Series) -> dict[str, float]:
    """Compute M_u0.9, M_u0.5 (positive M_i) and M_d0.1 (negative M_i).

    Parameters
    ----------
    mi : pd.Series  Full M_i series (NaN values are dropped internally).

    Returns
    -------
    dict with keys 'M_u0.9', 'M_u0.5', 'M_d0.1'.
    """
    mi = mi.dropna()

    gains = mi[mi > 0].values
    losses = mi[mi < 0].values

    assert len(gains) > 0, "No positive M_i values found."
    assert len(losses) > 0, "No negative M_i values found."

    m_u09 = float(np.percentile(gains, 90))
    m_u05 = float(np.percentile(gains, 50))
    m_d01 = float(np.percentile(losses, 10))  # most negative typical loss

    assert m_u09 > 0, "M_u0.9 should be positive."
    assert m_u05 > 0, "M_u0.5 should be positive."
    assert m_d01 < 0, "M_d0.1 should be negative."

    return {"M_u0.9": m_u09, "M_u0.5": m_u05, "M_d0.1": m_d01}


# ---------------------------------------------------------------------------
# Full pipeline for one asset
# ---------------------------------------------------------------------------

def run_streak_analysis(prices: pd.Series, asset_name: str = "asset"
                        ) -> dict:
    """Run the complete streak analysis pipeline for one asset.

    Parameters
    ----------
    prices     : pd.Series  Daily closing prices sorted ascending.
    asset_name : str        Label for logging.

    Returns
    -------
    dict with keys:
        mi, direction, rise_lengths, fall_lengths,
        rise_freq, fall_freq,
        u_n_rise, u_n_fall, u_n,
        M_u0.9, M_u0.5, M_d0.1,
        total_rise_streaks, total_fall_streaks,
        max_rise_streak, max_fall_streak
    """
    print(f"\n=== Streak Analysis: {asset_name.upper()} ===")
    print(f"Price series: {len(prices)} observations "
          f"({prices.index[0].date()} to {prices.index[-1].date()})")

    # Step 2 – compute M_i
    mi = compute_mi(prices)

    # Step 3 – label direction
    direction = label_direction(mi)
    print(f"Rise days: {(direction == 1).sum()}, "
          f"Fall days: {(direction == -1).sum()}")

    # Step 4 – identify streaks
    rise_lengths, fall_lengths = identify_streaks(direction)
    print(f"Rise streaks: {len(rise_lengths)}, "
          f"Fall streaks: {len(fall_lengths)}")
    print(f"Max rise streak: {max(rise_lengths) if rise_lengths else 0}, "
          f"Max fall streak: {max(fall_lengths) if fall_lengths else 0}")

    # Step 5 – frequency tables
    rise_freq = build_freq_table(rise_lengths)
    fall_freq = build_freq_table(fall_lengths)

    # Step 6 – determine u_n
    u_n_rise = determine_un(rise_freq, threshold=0.90)
    u_n_fall = determine_un(fall_freq, threshold=0.90)
    u_n = max(u_n_rise, u_n_fall)  # conservative choice
    print(f"u_n_rise={u_n_rise}, u_n_fall={u_n_fall}, u_n={u_n}")

    # Step 7 – percentile thresholds
    thresholds = compute_percentile_thresholds(mi)
    print(f"M_u0.9={thresholds['M_u0.9']:.6f}, "
          f"M_u0.5={thresholds['M_u0.5']:.6f}, "
          f"M_d0.1={thresholds['M_d0.1']:.6f}")

    return {
        "mi": mi,
        "direction": direction,
        "rise_lengths": rise_lengths,
        "fall_lengths": fall_lengths,
        "rise_freq": rise_freq,
        "fall_freq": fall_freq,
        "u_n_rise": u_n_rise,
        "u_n_fall": u_n_fall,
        "u_n": u_n,
        "M_u0.9": thresholds["M_u0.9"],
        "M_u0.5": thresholds["M_u0.5"],
        "M_d0.1": thresholds["M_d0.1"],
        "total_rise_streaks": len(rise_lengths),
        "total_fall_streaks": len(fall_lengths),
        "max_rise_streak": max(rise_lengths) if rise_lengths else 0,
        "max_fall_streak": max(fall_lengths) if fall_lengths else 0,
    }
