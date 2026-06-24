"""
exp_4 Runner: Value at Risk (VaR) Computation.

Computes static and rolling VaR for gold and bitcoin at 95% and 99%
confidence levels. Exports VaR time series for use in exp_5.
"""
import os
import sys
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.download import get_gold_prices, get_btc_prices
from src.var_model import run_var_analysis
from src.visualization import plot_rolling_var

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

TRAIN_FRAC = 0.70
WINDOW = 252


def main() -> dict:
    print("=" * 60)
    print("EXP 4: Value at Risk (VaR) Computation")
    print("=" * 60)

    gold_prices = get_gold_prices()
    btc_prices = get_btc_prices()

    all_var_results = {}

    for asset_name, prices in [("gold", gold_prices), ("btc", btc_prices)]:
        var_res = run_var_analysis(
            prices,
            train_frac=TRAIN_FRAC,
            window=WINDOW,
            confidence_levels=(0.95, 0.99),
            asset_name=asset_name,
        )
        all_var_results[asset_name] = var_res

        # Save rolling VaR for test period (aligned with test dates)
        test_var = var_res["test_rolling_var"]
        var_csv = os.path.join(RESULTS_DIR, f"exp4_rolling_var_{asset_name}.csv")
        test_var.to_csv(var_csv)
        print(f"  Rolling VaR test period saved: {var_csv}")

        # Static VaR summary
        static_var = var_res["static_var"]
        print(f"  Static VaR ({asset_name.upper()}):")
        for cl, v in static_var.items():
            print(f"    VaR_{int(cl*100)}: {v*100:.3f}%")

        # Breach analysis
        br95 = var_res["breach_stats_95"]
        br99 = var_res["breach_stats_99"]
        summary = {
            "asset": asset_name,
            "static_var_95": static_var[0.95],
            "static_var_99": static_var[0.99],
            "breach_rate_95": br95["breach_rate"],
            "breach_rate_99": br99["breach_rate"],
            "n_test_days": br95["n_total"],
            "n_breaches_95": br95["n_breaches"],
            "n_breaches_99": br99["n_breaches"],
        }
        summary_path = os.path.join(RESULTS_DIR, f"exp4_var_summary_{asset_name}.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        # Visualization
        try:
            plot_rolling_var(
                var_res["returns"],
                var_res["rolling_var"],
                asset_name,
                var_res["split_idx"],
            )
        except Exception as e:
            print(f"  Plot skipped for {asset_name}: {e}")

    # Save combined static VaR params
    static_params = {
        asset: {
            f"VaR_{int(cl*100)}": val
            for cl, val in all_var_results[asset]["static_var"].items()
        }
        for asset in ["gold", "btc"]
    }
    static_path = os.path.join(RESULTS_DIR, "exp4_static_var_params.json")
    with open(static_path, "w") as f:
        json.dump(static_params, f, indent=2)

    print("\n[EXP 4] Complete.")
    return all_var_results


if __name__ == "__main__":
    main()
