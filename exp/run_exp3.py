"""
exp_3 Runner: Price Prediction Model Comparison.

Trains and evaluates Att-BiLSTM, BiLSTM, LSTM, GRU, ARIMA, HMM,
XGBoost, and Holt-Winters on gold and bitcoin price data.
Reproduces Table 1 from the paper and prediction visualizations.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.download import get_gold_prices, get_btc_prices
from src.models import run_all_models, build_results_table
from src.visualization import plot_predictions, plot_metrics_heatmap

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Paper target values for Att-BiLSTM (for comparison)
PAPER_TARGETS = {
    "gold": {"RMSE": 19.01, "MAE": 13.98, "MAPE": 0.7626, "R2": 0.9392},
    "btc":  {"RMSE": 1479,  "MAE": 906,   "MAPE": 2.8775,  "R2": 0.9929},
}


def main(epochs: int = 50) -> dict:
    print("=" * 60)
    print("EXP 3: Price Prediction Model Comparison")
    print("=" * 60)

    gold_prices = get_gold_prices()
    btc_prices = get_btc_prices()

    all_results = {}
    all_pred_series = {}

    for asset_name, prices in [("gold", gold_prices), ("btc", btc_prices)]:
        print(f"\n--- Training all models for {asset_name.upper()} ---")
        metrics, preds_dict, data = run_all_models(
            prices,
            asset_name=asset_name,
            epochs=epochs,
            seed=42,
            save_dir=RESULTS_DIR,
        )
        all_results[asset_name] = metrics
        all_pred_series[asset_name] = preds_dict

        # Save test predictions for use in exp_5
        att_preds = preds_dict.get("Att-BiLSTM", np.array([]))
        test_dates = prices.index[-(len(att_preds)):]  # approximate alignment
        pred_series = pd.Series(att_preds, index=test_dates, name="pred")
        pred_series.to_csv(
            os.path.join(RESULTS_DIR, f"exp3_predictions_{asset_name}.csv")
        )

        # Visualization: prediction curves
        plot_predictions(data["y_test"], preds_dict, asset_name, last_n=200)

        # Print metrics table
        print(f"\n  Metrics for {asset_name.upper()}:")
        for model, m in metrics.items():
            print(f"    {model:15s}  RMSE={m['RMSE']:10.4f}  "
                  f"MAE={m['MAE']:10.4f}  "
                  f"MAPE={m['MAPE']:8.4f}%  "
                  f"R2={m['R2']:.6f}")

        # Paper comparison for Att-BiLSTM
        if asset_name in PAPER_TARGETS:
            targets = PAPER_TARGETS[asset_name]
            computed = metrics.get("Att-BiLSTM", {})
            print(f"\n  Att-BiLSTM vs. Paper targets ({asset_name.upper()}):")
            for met in ["RMSE", "MAE", "MAPE", "R2"]:
                t_val = targets[met]
                c_val = computed.get(met, float("nan"))
                rel_err = abs(c_val - t_val) / t_val * 100 if t_val else float("nan")
                flag = "✓" if rel_err < 10 else "⚠"
                print(f"    {met}: computed={c_val:.4f}  paper={t_val}  "
                      f"rel_err={rel_err:.1f}%  {flag}")

    # Build Table 1 replica
    results_df = build_results_table(all_results["gold"], all_results["btc"])
    table_path = os.path.join(RESULTS_DIR, "exp3_table1.csv")
    results_df.to_csv(table_path)
    print(f"\nTable 1 saved to {table_path}")
    print(results_df.to_string())

    # Heatmap visualization
    try:
        plot_metrics_heatmap(results_df.reset_index())
    except Exception as e:
        print(f"  Heatmap plot skipped: {e}")

    print("\n[EXP 3] Complete.")
    return all_results


if __name__ == "__main__":
    main(epochs=50)
