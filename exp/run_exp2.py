"""
exp_2 Runner: Exponential Position Sizing Model.

Uses outputs from exp_1 (or placeholders) to compute position sizing
schedules for gold and bitcoin. Runs sensitivity analysis over commission rates.
"""
import os
import sys
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.position_sizing import compute_y_i, build_sizing_table, sensitivity_analysis
from src.visualization import plot_position_sizing

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Load exp_1 outputs or use placeholders
# ─────────────────────────────────────────────────────────────────────────────

def load_exp1_params(asset: str) -> dict:
    """Load exp_1 statistical outputs for an asset."""
    path = os.path.join(RESULTS_DIR, f"exp1_summary_{asset}.json")
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        return d
    # Placeholder values as specified in exp_2 data_requirements
    placeholders = {
        "gold": {"u_n": 5, "M_u05": 0.0041, "M_d01": -0.0082},
        "btc":  {"u_n": 5, "M_u05": 0.030,  "M_d01": -0.060},
    }
    print(f"  [exp_2] exp_1 outputs not found for {asset}; using placeholders.")
    return placeholders[asset]


# ─────────────────────────────────────────────────────────────────────────────

def main() -> dict:
    print("=" * 60)
    print("EXP 2: Exponential Position Sizing Model")
    print("=" * 60)

    configs = {
        "gold": {
            "default_commission": 0.010,
            "commission_rates": [0.002, 0.004, 0.006, 0.008, 0.010, 0.012],
            "PRO": 500.0,
        },
        "btc": {
            "default_commission": 0.025,
            "commission_rates": [0.015, 0.020, 0.025, 0.030, 0.035],
            "PRO": 500.0,
        },
    }

    all_results = {}

    for asset, cfg in configs.items():
        params = load_exp1_params(asset)
        u_n = int(params["u_n"])
        M_u05 = float(params["M_u05"])
        M_d01 = float(params["M_d01"])
        a_default = cfg["default_commission"]
        PRO = cfg["PRO"]

        print(f"\n--- {asset.upper()} (default commission={a_default*100:.1f}%) ---")
        print(f"  u_n={u_n}, M_u05={M_u05:.6f}, M_d01={M_d01:.6f}")

        # Default position sizing
        y_i, fit_params = compute_y_i(u_n, M_u05, M_d01, a_default, PRO)

        print(f"  Exponential fit: alpha={fit_params['alpha']:.4f}, "
              f"beta={fit_params['beta']:.4f}, R²={fit_params['r2']:.6f}")
        print(f"  Sum y_i = ${np.sum(y_i):.6f} (target: ${PRO:.0f})")

        table = build_sizing_table(y_i, asset)
        print(table.to_string(index=False))

        # Save y_i for use in exp_5
        np.save(os.path.join(RESULTS_DIR, f"exp2_y_i_{asset}.npy"), y_i)
        table.to_csv(os.path.join(RESULTS_DIR, f"exp2_sizing_table_{asset}.csv"),
                     index=False)

        # Visualization
        plot_position_sizing(
            fit_params["raw_positions"],
            fit_params["s_i"],
            y_i,
            asset,
            a_default,
        )

        # Sensitivity analysis
        sens_df = sensitivity_analysis(
            u_n, M_u05, M_d01, cfg["commission_rates"], PRO, asset
        )
        sens_path = os.path.join(RESULTS_DIR, f"exp2_sensitivity_{asset}.csv")
        sens_df.drop(columns=["y_i"], errors="ignore").to_csv(sens_path, index=False)
        print(f"\n  Sensitivity table saved to {sens_path}")
        print(sens_df.drop(columns=["y_i"], errors="ignore").to_string(index=False))

        all_results[asset] = {
            "u_n": u_n,
            "M_u05": M_u05,
            "M_d01": M_d01,
            "a_default": a_default,
            "y_i": y_i,
            "fit_params": fit_params,
            "sensitivity": sens_df,
        }

    print("\n[EXP 2] Complete.")
    return all_results


if __name__ == "__main__":
    main()
