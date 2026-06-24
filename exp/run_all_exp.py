"""
run_all_exp.py — Complete EXP 5 & EXP 6 pipeline runner.

EXP 5: Full trading simulation (BTC + Gold) with hard break-even exit,
        max_hold_days=180, dynamic sizing, no prediction filter.
EXP 6: Commission sensitivity sweep for Gold [0.2%–1.2%] and BTC [1.5%–3.5%].
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.download import get_btc_prices, get_gold_prices
from src.position_sizing import compute_y_i
from src.trading_simulation import run_simulation, summarize_combined

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS, exist_ok=True)

TRAIN_FRAC   = 0.70
INITIAL_CAP  = 500.0
MAX_HOLD     = 180

GOLD_COMM    = 0.010
BTC_COMM     = 0.025

GOLD_COMM_RATES = [0.002, 0.004, 0.006, 0.008, 0.010, 0.012]
BTC_COMM_RATES  = [0.015, 0.020, 0.025, 0.030, 0.035]

PAPER_TARGET = 216133.0


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_exp1_params(asset: str) -> dict:
    path = os.path.join(RESULTS, f"exp1_summary_{asset}.json")
    with open(path) as f:
        return json.load(f)


def load_predictions(asset: str, test_index: pd.DatetimeIndex) -> pd.Series:
    """Load att-bilstm predictions; fall back to constant if unavailable."""
    path = os.path.join(RESULTS, f"exp3_predictions_{asset}.csv")
    try:
        df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        col = (
            "predicted" if "predicted" in df.columns
            else "pred" if "pred" in df.columns
            else df.columns[0]
        )
        s = df[col].reindex(test_index, method="ffill")
        if s.isna().all():
            raise ValueError("All NaN after reindex")
        print(f"  Predictions loaded for {asset}: {len(s.dropna())} aligned rows")
        return s
    except Exception as exc:
        print(f"  [WARN] Prediction load failed for {asset}: {exc} → using fallback 1e9")
        return pd.Series(1e9, index=test_index)


def load_var(asset: str, test_index: pd.DatetimeIndex) -> pd.Series:
    """Load rolling VaR 95%; fall back to 1.0 (no blocking) if unavailable."""
    path = os.path.join(RESULTS, f"exp4_rolling_var_{asset}.csv")
    try:
        df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        col = (
            "var_95" if "var_95" in df.columns
            else "VaR_95" if "VaR_95" in df.columns
            else df.columns[0]
        )
        s = df[col].reindex(test_index, method="ffill")
        if s.isna().all():
            raise ValueError("All NaN after reindex")
        print(f"  VaR loaded for {asset}: column='{col}', {len(s.dropna())} aligned rows")
        return s
    except Exception as exc:
        print(f"  [WARN] VaR load failed for {asset}: {exc} → using fallback 1.0")
        return pd.Series(1.0, index=test_index)


def split_prices(prices: pd.Series) -> tuple[pd.Series, pd.Series]:
    n_train = int(len(prices) * TRAIN_FRAC)
    return prices.iloc[:n_train], prices.iloc[n_train:]


def _savefig(fig: plt.Figure, fname: str) -> None:
    path = os.path.join(RESULTS, fname)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# EXP 5
# ─────────────────────────────────────────────────────────────────────────────

def run_exp5() -> dict:
    print("\n" + "=" * 65)
    print("EXP 5 — Full Trading Simulation (max_hold_days=180)")
    print("=" * 65)

    gold_prices = get_gold_prices()
    btc_prices  = get_btc_prices()

    asset_configs = {
        "gold": {"prices": gold_prices, "comm": GOLD_COMM},
        "btc":  {"prices": btc_prices,  "comm": BTC_COMM},
    }

    results = {}

    for asset, cfg in asset_configs.items():
        print(f"\n--- {asset.upper()} ---")
        params  = load_exp1_params(asset)
        u_n     = int(params["u_n"])
        M_u05   = float(params["M_u05"])
        M_d01   = float(params["M_d01"])
        comm    = cfg["comm"]

        print(f"  u_n={u_n}, M_u05={M_u05:.6f}, M_d01={M_d01:.6f}, comm={comm*100:.1f}%")

        y_i, _ = compute_y_i(u_n, M_u05, M_d01, comm, INITIAL_CAP)
        print(f"  y_i = {[round(v, 2) for v in y_i]}  (sum=${y_i.sum():.2f})")

        _, test_prices = split_prices(cfg["prices"])
        print(f"  Test period: {test_prices.index[0].date()} → "
              f"{test_prices.index[-1].date()} ({len(test_prices)} days)")

        predictions = load_predictions(asset, test_prices.index)
        var_series  = load_var(asset, test_prices.index)

        sim = run_simulation(
            prices=test_prices,
            y_i=y_i,
            predictions=predictions,
            var_series=var_series,
            commission_rate=comm,
            u_n=u_n,
            initial_capital=INITIAL_CAP,
            asset_name=asset,
            use_prediction_filter=False,
            dynamic_sizing=True,
            max_hold_days=MAX_HOLD,
        )

        results[asset] = sim

        # Save daily records
        daily_fname = f"exp5_daily_{asset}.csv"
        sim["daily_records"].to_csv(os.path.join(RESULTS, daily_fname), index=False)
        print(f"  Saved: {daily_fname}")

        # Save trade log
        trades_fname = f"exp5_trades_{asset}.csv"
        if not sim["trade_log"].empty:
            sim["trade_log"].to_csv(os.path.join(RESULTS, trades_fname), index=False)
        else:
            pd.DataFrame().to_csv(os.path.join(RESULTS, trades_fname), index=False)
        print(f"  Saved: {trades_fname}")

    # ── Individual portfolio plots (Figs 9 & 10) ────────────────────────────
    _plot_portfolio_single(
        results["gold"]["daily_records"],
        results["gold"]["final_value"],
        "Gold",
        "goldenrod",
        "exp5_gold_portfolio.png",
        fig_label="Figure 9 Replica",
    )
    _plot_portfolio_single(
        results["btc"]["daily_records"],
        results["btc"]["final_value"],
        "BTC",
        "darkorange",
        "exp5_btc_portfolio.png",
        fig_label="Figure 10 Replica",
    )

    # ── Summary ─────────────────────────────────────────────────────────────
    fv_btc  = results["btc"]["final_value"]
    fv_gold = results["gold"]["final_value"]
    combined = fv_btc + fv_gold

    ret_btc  = (fv_btc  - INITIAL_CAP) / INITIAL_CAP * 100.0
    ret_gold = (fv_gold - INITIAL_CAP) / INITIAL_CAP * 100.0
    ret_comb = (combined - 2 * INITIAL_CAP) / (2 * INITIAL_CAP) * 100.0

    n_btc_buys   = results["btc"]["n_buy_trades"]
    n_btc_sells  = results["btc"]["n_sell_trades"]
    n_gold_buys  = results["gold"]["n_buy_trades"]
    n_gold_sells = results["gold"]["n_sell_trades"]

    print("\n" + "=" * 50)
    print("EXP 5 SUMMARY")
    print("=" * 50)
    print(f"  BTC  final value : ${fv_btc:>12,.2f}  ({ret_btc:+.2f}%)  "
          f"[{n_btc_buys} buys, {n_btc_sells} sells]")
    print(f"  Gold final value : ${fv_gold:>12,.2f}  ({ret_gold:+.2f}%)  "
          f"[{n_gold_buys} buys, {n_gold_sells} sells]")
    print(f"  Combined         : ${combined:>12,.2f}  ({ret_comb:+.2f}%)")
    print(f"  Paper target     : ${PAPER_TARGET:>12,.0f}")

    summary = {
        "btc_final":              round(fv_btc, 4),
        "gold_final":             round(fv_gold, 4),
        "combined":               round(combined, 4),
        "btc_return_pct":         round(ret_btc, 4),
        "gold_return_pct":        round(ret_gold, 4),
        "combined_return_pct":    round(ret_comb, 4),
        "n_btc_buys":             n_btc_buys,
        "n_btc_sells":            n_btc_sells,
        "n_gold_buys":            n_gold_buys,
        "n_gold_sells":           n_gold_sells,
        "paper_target_combined":  PAPER_TARGET,
    }
    with open(os.path.join(RESULTS, "exp5_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("  Saved: exp5_summary.json")

    return results


def _plot_portfolio_single(
    records: pd.DataFrame,
    final_val: float,
    label: str,
    color: str,
    fname: str,
    fig_label: str = "",
) -> None:
    """Plot a single-asset daily portfolio value curve."""
    try:
        plt.style.use("seaborn-v0_8")
    except OSError:
        plt.style.use("seaborn")

    fig, ax = plt.subplots(figsize=(14, 5))

    if not records.empty and "total" in records.columns:
        dates = pd.to_datetime(records["date"])
        ax.plot(dates, records["total"], color=color, linewidth=1.5,
                label=f"{label} Portfolio Value")
        ax.fill_between(dates, INITIAL_CAP, records["total"],
                        where=records["total"] >= INITIAL_CAP,
                        alpha=0.15, color="green", label="Above initial")
        ax.fill_between(dates, INITIAL_CAP, records["total"],
                        where=records["total"] < INITIAL_CAP,
                        alpha=0.15, color="red", label="Below initial")

    ax.axhline(INITIAL_CAP, linestyle="--", color="gray", linewidth=1.2,
               label=f"Initial ${INITIAL_CAP:,.0f}")
    ax.set_title(
        f"{fig_label}: {label} Daily Portfolio Value  "
        f"(Final: ${final_val:,.2f})",
        fontsize=12,
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value (USD)")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.legend(fontsize=9)
    plt.tight_layout()
    _savefig(fig, fname)


# ─────────────────────────────────────────────────────────────────────────────
# EXP 6
# ─────────────────────────────────────────────────────────────────────────────

def run_exp6() -> dict:
    print("\n" + "=" * 65)
    print("EXP 6 — Commission Sensitivity (max_hold_days=180)")
    print("=" * 65)

    gold_prices = get_gold_prices()
    btc_prices  = get_btc_prices()

    asset_configs = {
        "gold": {"prices": gold_prices, "rates": GOLD_COMM_RATES},
        "btc":  {"prices": btc_prices,  "rates": BTC_COMM_RATES},
    }

    all_dfs: dict[str, pd.DataFrame] = {}

    for asset, cfg in asset_configs.items():
        print(f"\n--- {asset.upper()} sensitivity ---")
        params = load_exp1_params(asset)
        u_n    = int(params["u_n"])
        M_u05  = float(params["M_u05"])
        M_d01  = float(params["M_d01"])

        _, test_prices = split_prices(cfg["prices"])
        predictions    = load_predictions(asset, test_prices.index)
        var_series     = load_var(asset, test_prices.index)

        rows = []
        for comm in cfg["rates"]:
            print(f"  [{asset}] commission={comm*100:.2f}%")
            y_i, _ = compute_y_i(u_n, M_u05, M_d01, comm, INITIAL_CAP)
            sim = run_simulation(
                prices=test_prices,
                y_i=y_i,
                predictions=predictions,
                var_series=var_series,
                commission_rate=comm,
                u_n=u_n,
                initial_capital=INITIAL_CAP,
                asset_name=asset,
                use_prediction_filter=False,
                dynamic_sizing=True,
                max_hold_days=MAX_HOLD,
            )
            rows.append({
                "commission_pct": round(comm * 100, 3),
                "final_value":    round(sim["final_value"], 4),
                "net_profit":     round(sim["net_profit"], 4),
                "return_pct":     round(sim["total_return_pct"], 4),
            })

        df = pd.DataFrame(rows)
        all_dfs[asset] = df

        csv_fname = f"exp6_{asset}_sensitivity.csv"
        df.to_csv(os.path.join(RESULTS, csv_fname), index=False)
        print(f"\n  {asset.upper()} sensitivity table:")
        print(df.to_string(index=False))
        print(f"  Saved: {csv_fname}")

        _plot_sensitivity(df, asset, f"exp6_{asset}_sensitivity.png")

    # ── exp6_summary.json ────────────────────────────────────────────────────
    gold_be = _interpolate_breakeven(all_dfs["gold"])
    btc_all_profitable = bool((all_dfs["btc"]["net_profit"] > 0).all())

    best_btc_row  = all_dfs["btc"].loc[all_dfs["btc"]["final_value"].idxmax()]
    best_gold_row = all_dfs["gold"].loc[all_dfs["gold"]["final_value"].idxmax()]

    exp6_summary = {
        "gold_breakeven_commission_pct": gold_be,
        "btc_all_profitable":            btc_all_profitable,
        "best_btc_commission_pct":       float(best_btc_row["commission_pct"]),
        "best_gold_commission_pct":      float(best_gold_row["commission_pct"]),
    }
    with open(os.path.join(RESULTS, "exp6_summary.json"), "w") as f:
        json.dump(exp6_summary, f, indent=2)
    print(f"\n  exp6_summary: {exp6_summary}")
    print("  Saved: exp6_summary.json")

    return all_dfs


def _interpolate_breakeven(df: pd.DataFrame) -> float | None:
    """Linear interpolation for commission where net_profit crosses zero."""
    df = df.sort_values("commission_pct").copy()
    profits = df["net_profit"].values
    rates   = df["commission_pct"].values
    for i in range(len(profits) - 1):
        if profits[i] >= 0 and profits[i + 1] < 0:
            r0, r1 = rates[i], rates[i + 1]
            p0, p1 = profits[i], profits[i + 1]
            return float(r0 + (r1 - r0) * (-p0 / (p1 - p0)))
    if all(p < 0 for p in profits):
        return float(rates[0])
    return None  # always profitable


def _plot_sensitivity(df: pd.DataFrame, asset: str, fname: str) -> None:
    """Figure 11/12 replica: final_value vs commission_pct."""
    try:
        plt.style.use("seaborn-v0_8")
    except OSError:
        plt.style.use("seaborn")

    color = "goldenrod" if asset == "gold" else "darkorange"
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(df["commission_pct"], df["final_value"],
            color=color, marker="o", linewidth=2, markersize=7,
            label=f"{asset.upper()} Final Value")
    ax.axhline(INITIAL_CAP, linestyle="--", color="gray", linewidth=1.5,
               label=f"Break-even (${INITIAL_CAP:,.0f})")
    ax.fill_between(df["commission_pct"], INITIAL_CAP, df["final_value"],
                    where=df["final_value"] >= INITIAL_CAP,
                    alpha=0.12, color="green", label="Profit zone")
    ax.fill_between(df["commission_pct"], INITIAL_CAP, df["final_value"],
                    where=df["final_value"] < INITIAL_CAP,
                    alpha=0.12, color="red", label="Loss zone")

    # Annotate each point
    for _, row in df.iterrows():
        ax.annotate(
            f"${row['final_value']:,.0f}",
            xy=(row["commission_pct"], row["final_value"]),
            xytext=(0, 8), textcoords="offset points",
            ha="center", fontsize=7.5,
        )

    asset_label = "Gold" if asset == "gold" else "Bitcoin"
    fig_num = "11" if asset == "gold" else "12"
    ax.set_title(
        f"Figure {fig_num} Replica: {asset_label} — Commission Sensitivity",
        fontsize=12,
    )
    ax.set_xlabel("Commission Rate (%)", fontsize=10)
    ax.set_ylabel("Final Portfolio Value (USD)", fontsize=10)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.legend(fontsize=9)
    plt.tight_layout()
    _savefig(fig, fname)


# ─────────────────────────────────────────────────────────────────────────────
# Summary table
# ─────────────────────────────────────────────────────────────────────────────

def print_summary_table(exp5_results: dict, exp6_dfs: dict) -> None:
    print("\n" + "=" * 70)
    print("FINAL RESULTS SUMMARY TABLE")
    print("=" * 70)

    # EXP 5
    fv_btc   = exp5_results["btc"]["final_value"]
    fv_gold  = exp5_results["gold"]["final_value"]
    combined = fv_btc + fv_gold

    print("\n── EXP 5: Trading Simulation ──────────────────────────────────────")
    print(f"  {'Asset':<12} {'Final Value':>14} {'Return %':>10} "
          f"{'Buys':>6} {'Sells':>7}")
    print(f"  {'-'*12} {'-'*14} {'-'*10} {'-'*6} {'-'*7}")

    for asset in ["btc", "gold"]:
        sim = exp5_results[asset]
        ret = (sim["final_value"] - INITIAL_CAP) / INITIAL_CAP * 100
        print(f"  {asset.upper():<12} ${sim['final_value']:>13,.2f} {ret:>+9.2f}% "
              f"{sim['n_buy_trades']:>6} {sim['n_sell_trades']:>7}")

    ret_comb = (combined - 2 * INITIAL_CAP) / (2 * INITIAL_CAP) * 100
    print(f"  {'COMBINED':<12} ${combined:>13,.2f} {ret_comb:>+9.2f}%")
    print(f"  {'Paper target':<12} ${PAPER_TARGET:>13,.0f}")

    # EXP 6
    print("\n── EXP 6: Commission Sensitivity ──────────────────────────────────")
    for asset in ["gold", "btc"]:
        df = exp6_dfs[asset]
        print(f"\n  {asset.upper()}:")
        print(f"  {'Commission %':>14} {'Final Value':>14} {'Net Profit':>12} {'Return %':>10}")
        print(f"  {'-'*14} {'-'*14} {'-'*12} {'-'*10}")
        for _, row in df.iterrows():
            print(f"  {row['commission_pct']:>13.3f}% ${row['final_value']:>13,.2f} "
                  f"${row['net_profit']:>11,.2f} {row['return_pct']:>+9.2f}%")

    print("\n" + "=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    exp5_results = run_exp5()
    exp6_dfs     = run_exp6()
    print_summary_table(exp5_results, exp6_dfs)
    print("\n[DONE] All EXP 5 & EXP 6 results saved to results/")


if __name__ == "__main__":
    main()
