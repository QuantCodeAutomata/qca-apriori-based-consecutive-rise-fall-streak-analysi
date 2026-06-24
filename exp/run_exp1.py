"""
exp_1 Runner: Apriori-Based Consecutive Rise/Fall Streak Analysis.

Downloads gold and bitcoin data, computes M_i, identifies streaks,
determines u_n and percentile thresholds, and saves results.
"""
import os
import sys
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.download import get_gold_prices, get_btc_prices
from src.streak_analysis import run_streak_analysis
from src.visualization import plot_streak_frequency

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def main() -> dict:
    """Run streak analysis for gold and bitcoin; save results."""
    print("=" * 60)
    print("EXP 1: Apriori-Based Streak Analysis")
    print("=" * 60)

    gold_prices = get_gold_prices()
    btc_prices = get_btc_prices()

    results = {}

    for asset_name, prices in [("gold", gold_prices), ("btc", btc_prices)]:
        res = run_streak_analysis(prices, asset_name)
        results[asset_name] = res

        # --- Save frequency tables ---
        rise_csv = os.path.join(RESULTS_DIR, f"exp1_rise_freq_{asset_name}.csv")
        fall_csv = os.path.join(RESULTS_DIR, f"exp1_fall_freq_{asset_name}.csv")
        res["rise_freq"].to_csv(rise_csv, index=False)
        res["fall_freq"].to_csv(fall_csv, index=False)

        # --- Visualization (Figures 7 & 8) ---
        plot_streak_frequency(
            res["rise_freq"], res["fall_freq"], res["u_n"], asset_name
        )

        # --- Summary ---
        summary = {
            "asset": asset_name,
            "n_observations": len(prices),
            "start_date": str(prices.index[0].date()),
            "end_date": str(prices.index[-1].date()),
            "u_n": int(res["u_n"]),
            "u_n_rise": int(res["u_n_rise"]),
            "u_n_fall": int(res["u_n_fall"]),
            "M_u09": float(res["M_u0.9"]),
            "M_u05": float(res["M_u0.5"]),
            "M_d01": float(res["M_d0.1"]),
            "total_rise_streaks": int(res["total_rise_streaks"]),
            "total_fall_streaks": int(res["total_fall_streaks"]),
            "max_rise_streak": int(res["max_rise_streak"]),
            "max_fall_streak": int(res["max_fall_streak"]),
        }

        summary_path = os.path.join(RESULTS_DIR, f"exp1_summary_{asset_name}.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\nSummary for {asset_name.upper()}:")
        for k, v in summary.items():
            print(f"  {k}: {v}")

    print("\n[EXP 1] Complete.")
    return results


if __name__ == "__main__":
    main()
