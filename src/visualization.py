"""
Visualization utilities for all experiments.
Generates publication-quality plots saved to the results/ directory.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server environments
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def _savefig(fig: plt.Figure, filename: str) -> None:
    path = os.path.join(RESULTS_DIR, filename)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# exp_1 visualizations
# ---------------------------------------------------------------------------

def plot_streak_frequency(
    rise_freq: pd.DataFrame,
    fall_freq: pd.DataFrame,
    u_n: int,
    asset_name: str,
) -> None:
    """Bar charts of rise and fall streak frequencies (Figures 7 & 8 of paper)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Streak Frequency Distribution — {asset_name.upper()}", fontsize=13)

    # Rise frequency
    ax = axes[0]
    ax.bar(rise_freq["streak_length"], rise_freq["frequency"],
           color="steelblue", edgecolor="white", alpha=0.85, label="Frequency")
    ax2 = ax.twinx()
    ax2.plot(rise_freq["streak_length"], rise_freq["cumulative_frequency"],
             "r-o", markersize=5, label="Cumulative")
    ax2.axhline(0.9, linestyle="--", color="gray", linewidth=1)
    if u_n in rise_freq["streak_length"].values:
        ax.axvline(u_n, linestyle="--", color="orange", linewidth=1.5,
                   label=f"u_n={u_n}")
    ax.set_xlabel("Streak Length (days)")
    ax.set_ylabel("Frequency")
    ax2.set_ylabel("Cumulative Frequency")
    ax.set_title("Rise Streaks")
    ax.legend(loc="upper right")
    ax2.legend(loc="center right")

    # Fall frequency
    ax = axes[1]
    ax.bar(fall_freq["streak_length"], fall_freq["frequency"],
           color="tomato", edgecolor="white", alpha=0.85, label="Frequency")
    ax3 = ax.twinx()
    ax3.plot(fall_freq["streak_length"], fall_freq["cumulative_frequency"],
             "b-o", markersize=5, label="Cumulative")
    ax3.axhline(0.9, linestyle="--", color="gray", linewidth=1)
    if u_n in fall_freq["streak_length"].values:
        ax.axvline(u_n, linestyle="--", color="orange", linewidth=1.5,
                   label=f"u_n={u_n}")
    ax.set_xlabel("Streak Length (days)")
    ax.set_ylabel("Frequency")
    ax3.set_ylabel("Cumulative Frequency")
    ax.set_title("Fall Streaks")
    ax.legend(loc="upper right")
    ax3.legend(loc="center right")

    plt.tight_layout()
    _savefig(fig, f"exp1_streak_freq_{asset_name}.png")


# ---------------------------------------------------------------------------
# exp_2 visualizations
# ---------------------------------------------------------------------------

def plot_position_sizing(
    raw_positions: np.ndarray,
    s_i: np.ndarray,
    y_i: np.ndarray,
    asset_name: str,
    commission_pct: float,
) -> None:
    """Log-scale comparison of raw recurrence vs. exponential fit."""
    levels = np.arange(1, len(y_i) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Position Sizing Model — {asset_name.upper()} "
                 f"(commission={commission_pct*100:.1f}%)", fontsize=13)

    # Raw vs fitted (log scale)
    ax = axes[0]
    ax.semilogy(levels, raw_positions, "bo-", label="Raw recurrence p_i")
    ax.semilogy(levels, s_i, "r--s", label="Exponential fit s_i")
    ax.set_xlabel("Level i")
    ax.set_ylabel("Position size (log scale)")
    ax.set_title("Recurrence vs. Exponential Fit")
    ax.legend()
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # Normalized allocations
    ax = axes[1]
    ax.bar(levels, y_i, color="steelblue", edgecolor="white", alpha=0.85)
    ax.set_xlabel("Level i")
    ax.set_ylabel("Allocation (USD)")
    ax.set_title(f"Normalized y_i (sum = ${np.sum(y_i):.2f})")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    plt.tight_layout()
    _savefig(fig, f"exp2_position_sizing_{asset_name}.png")


# ---------------------------------------------------------------------------
# exp_3 visualizations
# ---------------------------------------------------------------------------

def plot_predictions(
    actual: np.ndarray,
    all_preds: dict[str, np.ndarray],
    asset_name: str,
    last_n: int = 200,
) -> None:
    """Plot actual vs predicted prices for all models."""
    n = min(last_n, len(actual))
    actual_plot = actual[-n:]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(actual_plot, "k-", linewidth=1.5, label="Actual", zorder=10)

    colors = plt.cm.tab10(np.linspace(0, 1, len(all_preds)))
    for (mname, preds), color in zip(all_preds.items(), colors):
        preds_plot = preds[-n:]
        ax.plot(preds_plot, "--", linewidth=0.9, alpha=0.75,
                label=mname, color=color)

    ax.set_xlabel(f"Test Day (last {n})")
    ax.set_ylabel("Price (USD)")
    ax.set_title(f"Price Predictions — {asset_name.upper()} (last {n} test days)")
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    _savefig(fig, f"exp3_predictions_{asset_name}.png")


def plot_metrics_heatmap(results_df: pd.DataFrame) -> None:
    """Heatmap of model metrics for gold and bitcoin."""
    import seaborn as sns

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Model Performance Metrics", fontsize=13)

    for ax, asset in zip(axes, ["Gold", "BTC"]):
        cols = [c for c in results_df.columns if c.startswith(asset + "_")]
        sub = results_df[cols].copy()
        sub.columns = [c.replace(asset + "_", "") for c in cols]
        # Normalize each metric to [0, 1] for visualization
        sub_norm = sub.copy()
        for col in sub.columns:
            mn, mx = sub[col].min(), sub[col].max()
            if mx > mn:
                sub_norm[col] = (sub[col] - mn) / (mx - mn)
        sns.heatmap(sub_norm, annot=sub.round(4), fmt="g",
                    cmap="RdYlGn_r", ax=ax, cbar=False,
                    linewidths=0.5)
        ax.set_title(f"{asset}")
        ax.set_xlabel("")

    plt.tight_layout()
    _savefig(fig, "exp3_metrics_heatmap.png")


# ---------------------------------------------------------------------------
# exp_4 visualizations
# ---------------------------------------------------------------------------

def plot_rolling_var(
    returns: pd.Series,
    rolling_var_df: pd.DataFrame,
    asset_name: str,
    split_idx: int,
) -> None:
    """Plot rolling VaR alongside daily returns with breach annotations."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(f"Rolling VaR — {asset_name.upper()}", fontsize=13)

    # Returns
    ax = axes[0]
    ax.fill_between(returns.index, returns.values, 0,
                    where=returns.values < 0, color="red", alpha=0.4, label="Loss")
    ax.fill_between(returns.index, returns.values, 0,
                    where=returns.values >= 0, color="green", alpha=0.3, label="Gain")
    ax.set_ylabel("Daily Return")
    ax.set_title("Daily Returns")
    ax.legend(fontsize=8)
    ax.axvline(returns.index[split_idx], color="navy", linestyle="--",
               linewidth=1, label="Train/Test split")

    # VaR
    ax = axes[1]
    for col in rolling_var_df.columns:
        ax.plot(rolling_var_df.index, rolling_var_df[col], label=col)
    ax.axvline(returns.index[split_idx], color="navy", linestyle="--", linewidth=1)
    ax.set_ylabel("VaR (positive loss threshold)")
    ax.set_title("Rolling VaR (252-day window)")
    ax.legend(fontsize=8)

    plt.tight_layout()
    _savefig(fig, f"exp4_rolling_var_{asset_name}.png")


# ---------------------------------------------------------------------------
# exp_5 visualizations
# ---------------------------------------------------------------------------

def plot_portfolio_value(
    gold_records: pd.DataFrame,
    btc_records: pd.DataFrame,
    gold_final: float,
    btc_final: float,
) -> None:
    """Plot cumulative portfolio value for gold and bitcoin (Figures 9 & 10)."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Gold (Figure 9)
    ax = axes[0]
    if not gold_records.empty and "total" in gold_records.columns:
        ax.plot(gold_records["date"], gold_records["total"],
                color="goldenrod", linewidth=1.5, label="Gold Portfolio")
        ax.axhline(500, linestyle="--", color="gray", linewidth=1, label="Initial $500")
        ax.set_title(f"Gold Portfolio Value (Final: ${gold_final:,.2f})")
        ax.set_ylabel("Portfolio Value (USD)")
        ax.legend()
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    # Bitcoin (Figure 10)
    ax = axes[1]
    if not btc_records.empty and "total" in btc_records.columns:
        ax.plot(btc_records["date"], btc_records["total"],
                color="darkorange", linewidth=1.5, label="BTC Portfolio")
        ax.axhline(500, linestyle="--", color="gray", linewidth=1, label="Initial $500")
        ax.set_title(f"Bitcoin Portfolio Value (Final: ${btc_final:,.2f})")
        ax.set_ylabel("Portfolio Value (USD)")
        ax.legend()
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    plt.tight_layout()
    _savefig(fig, "exp5_portfolio_value.png")


# ---------------------------------------------------------------------------
# exp_6 visualizations
# ---------------------------------------------------------------------------

def plot_fee_sensitivity(
    gold_sensitivity: pd.DataFrame,
    btc_sensitivity: pd.DataFrame,
) -> None:
    """Sensitivity plots: final portfolio value vs. commission rate (Figs 11 & 12)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Transaction Fee Sensitivity Analysis", fontsize=13)

    # Gold (Figure 11)
    ax = axes[0]
    ax.plot(gold_sensitivity["commission_pct"], gold_sensitivity["final_value"],
            "bo-", markersize=7, linewidth=2)
    ax.axhline(500, linestyle="--", color="red", linewidth=1.5,
               label="Break-even ($500)")
    ax.set_xlabel("Commission Rate (%)")
    ax.set_ylabel("Final Portfolio Value (USD)")
    ax.set_title("Gold — Commission Sensitivity")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    # Bitcoin (Figure 12)
    ax = axes[1]
    ax.plot(btc_sensitivity["commission_pct"], btc_sensitivity["final_value"],
            "ro-", markersize=7, linewidth=2)
    ax.axhline(500, linestyle="--", color="gray", linewidth=1.5,
               label="Break-even ($500)")
    ax.set_xlabel("Commission Rate (%)")
    ax.set_ylabel("Final Portfolio Value (USD)")
    ax.set_title("Bitcoin — Commission Sensitivity")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    plt.tight_layout()
    _savefig(fig, "exp6_fee_sensitivity.png")
