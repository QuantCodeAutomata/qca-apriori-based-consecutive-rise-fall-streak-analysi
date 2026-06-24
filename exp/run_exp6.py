"""
exp_6 Runner: Transaction Fee Sensitivity Analysis.

Runs the complete trading simulation at multiple commission rates
for gold (0.2%–1.2%) and bitcoin (1.5%–3.5%).
Replicates Figures 11 and 12 from the paper.
"""
import os
import sys
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.download import get_gold_prices, get_btc_prices
from src.sensitivity import (
    run_sensitivity,
    find_breakeven_commission,
    compute_elasticity,
    GOLD_COMMISSION_RATES,
    BTC_COMMISSION_RATES,
)
from src.visualization import plot_fee_sensitivity

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

TRAIN_FRAC = 0.70
INITIAL_CAPITAL = 500.0


def _load_params(asset: str) -> dict:
    """Load exp_1 params or use placeholders."""
    path = os.path.join(RESULTS_DIR, f"exp1_summary_{asset}.json")
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        return d
    defaults = {
        "gold": {"u_n": 5, "M_u05": 0.0041, "M_d01": -0.0082},
        "btc":  {"u_n": 5, "M_u05": 0.030,  "M_d01": -0.060},
    }
    print(f"  [exp6] Using placeholder params for {asset}.")
    return defaults[asset]


def _load_predictions(asset: str, test_index: pd.DatetimeIndex) -> pd.Series:
    pred_path = os.path.join(RESULTS_DIR, f"exp3_predictions_{asset}.csv")
    if os.path.exists(pred_path):
        df = pd.read_csv(pred_path, index_col=0, parse_dates=True)
        s = df.iloc[:, 0]
        s.index = pd.to_datetime(s.index)
        if hasattr(s.index, "tz") and s.index.tz is not None:
            s.index = s.index.tz_localize(None)
        return s.reindex(test_index, method="ffill")
    return pd.Series(np.nan, index=test_index)


def _load_var(asset: str, test_index: pd.DatetimeIndex) -> pd.Series:
    var_path = os.path.join(RESULTS_DIR, f"exp4_rolling_var_{asset}.csv")
    if os.path.exists(var_path):
        df = pd.read_csv(var_path, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index)
        if hasattr(df.index, "tz") and df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        col = "VaR_95" if "VaR_95" in df.columns else df.columns[0]
        return df[col].reindex(test_index, method="ffill")
    defaults = {"gold": 0.015, "btc": 0.10}
    return pd.Series(defaults[asset], index=test_index)


def main() -> dict:
    print("=" * 60)
    print("EXP 6: Transaction Fee Sensitivity Analysis")
    print("=" * 60)

    gold_prices = get_gold_prices()
    btc_prices = get_btc_prices()

    asset_configs = {
        "gold": {
            "prices": gold_prices,
            "commission_rates": GOLD_COMMISSION_RATES,
        },
        "btc": {
            "prices": btc_prices,
            "commission_rates": BTC_COMMISSION_RATES,
        },
    }

    sensitivity_dfs = {}

    for asset_name, cfg in asset_configs.items():
        print(f"\n--- {asset_name.upper()} Sensitivity ---")
        prices = cfg["prices"]

        params = _load_params(asset_name)
        u_n = int(params["u_n"])
        M_u05 = float(params.get("M_u05", params.get("M_u0.9", 0.004)))
        M_d01 = float(params.get("M_d01", params.get("M_d0.1", -0.008)))

        # Test period
        n_total = len(prices)
        n_train = int(n_total * TRAIN_FRAC)
        test_prices = prices.iloc[n_train:]

        predictions = _load_predictions(asset_name, test_prices.index)
        var_series = _load_var(asset_name, test_prices.index)

        sens_df = run_sensitivity(
            asset_name=asset_name,
            commission_rates=cfg["commission_rates"],
            u_n=u_n,
            M_u05=M_u05,
            M_d01=M_d01,
            prices=test_prices,
            predictions=predictions,
            var_series=var_series,
            initial_capital=INITIAL_CAPITAL,
            use_prediction_filter=False,
        )

        sensitivity_dfs[asset_name] = sens_df

        # Save results
        csv_path = os.path.join(RESULTS_DIR, f"exp6_sensitivity_{asset_name}.csv")
        sens_df.to_csv(csv_path, index=False)
        print(f"\n  Sensitivity table ({asset_name.upper()}):")
        print(sens_df[["commission_pct", "final_value", "net_profit", "return_pct"]].to_string(index=False))

        # Break-even analysis
        be = find_breakeven_commission(sens_df, INITIAL_CAPITAL)
        if be is not None:
            print(f"  Break-even commission: ~{be:.2f}%")
        else:
            print(f"  Strategy profitable at all tested commission rates.")

        # Elasticity
        elas = compute_elasticity(sens_df)
        print(f"  Profit elasticity: ${elas:.2f} per 1% commission increase")

    # Visualization (Figures 11 & 12)
    plot_fee_sensitivity(sensitivity_dfs["gold"], sensitivity_dfs["btc"])

    # Combined summary
    summary = {}
    for asset_name, sens_df in sensitivity_dfs.items():
        be = find_breakeven_commission(sens_df, INITIAL_CAPITAL)
        elas = compute_elasticity(sens_df)
        summary[asset_name] = {
            "breakeven_commission_pct": be,
            "profit_elasticity_per_pct": elas,
            "min_commission": float(sens_df["commission_pct"].min()),
            "max_commission": float(sens_df["commission_pct"].max()),
            "final_value_at_min": float(
                sens_df.loc[sens_df["commission_pct"].idxmin(), "final_value"]
            ),
            "final_value_at_max": float(
                sens_df.loc[sens_df["commission_pct"].idxmax(), "final_value"]
            ),
        }

    summary_path = os.path.join(RESULTS_DIR, "exp6_sensitivity_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n[EXP 6] Complete.")
    return sensitivity_dfs


if __name__ == "__main__":
    main()
