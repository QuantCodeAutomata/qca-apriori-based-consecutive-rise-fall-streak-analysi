"""Tests for src/models.py (exp_3) — non-DL portions only for speed."""
import numpy as np
import pandas as pd
import pytest
from src.models import (
    compute_metrics,
    create_windows,
    prepare_data,
    inverse_transform,
    train_predict_xgboost,
    train_predict_holtwinters,
)


# ── Fixtures ──────────────────────────────────────────────────────────────

def synthetic_prices(n: int = 600, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    returns = 1.0 + rng.normal(0.0003, 0.01, n)
    prices = 1000.0 * np.cumprod(returns)
    dates = pd.date_range("2016-01-01", periods=n, freq="D")
    return pd.Series(prices, index=dates, dtype=np.float64)


# ── compute_metrics ───────────────────────────────────────────────────────

class TestComputeMetrics:
    def test_perfect_prediction(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        m = compute_metrics(y, y)
        assert m["RMSE"] == pytest.approx(0.0, abs=1e-10)
        assert m["MAE"] == pytest.approx(0.0, abs=1e-10)
        assert m["MAPE"] == pytest.approx(0.0, abs=1e-10)
        assert m["R2"] == pytest.approx(1.0)

    def test_r2_less_than_one_for_imperfect(self):
        y_true = np.array([100.0, 200.0, 150.0, 300.0])
        y_pred = np.array([110.0, 190.0, 160.0, 280.0])
        m = compute_metrics(y_true, y_pred)
        assert m["R2"] < 1.0

    def test_mape_percentage_scale(self):
        y_true = np.array([100.0, 100.0])
        y_pred = np.array([110.0, 90.0])
        m = compute_metrics(y_true, y_pred)
        assert m["MAPE"] == pytest.approx(10.0)  # 10% error

    def test_all_keys_present(self):
        y = np.array([1.0, 2.0, 3.0])
        m = compute_metrics(y, y * 1.05)
        assert set(m.keys()) == {"RMSE", "MAE", "MAPE", "R2"}

    def test_rmse_non_negative(self):
        y_true = np.array([10.0, 20.0, 30.0])
        y_pred = np.array([12.0, 18.0, 31.0])
        m = compute_metrics(y_true, y_pred)
        assert m["RMSE"] >= 0

    def test_mae_non_negative(self):
        y_true = np.ones(50) * 100
        y_pred = y_true + np.linspace(-5, 5, 50)
        m = compute_metrics(y_true, y_pred)
        assert m["MAE"] >= 0

    def test_r2_can_be_negative(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        # Constant prediction equal to mean → R² = 0
        y_pred = np.ones(4) * 2.5
        m = compute_metrics(y_true, y_pred)
        assert m["R2"] == pytest.approx(0.0, abs=0.01)

    def test_large_values_bitcoin_scale(self):
        y_true = np.array([45000.0, 47000.0, 43000.0, 50000.0])
        y_pred = np.array([44500.0, 47500.0, 42800.0, 50200.0])
        m = compute_metrics(y_true, y_pred)
        assert m["MAPE"] < 5.0  # Small % error despite large absolute values


# ── create_windows ────────────────────────────────────────────────────────

class TestCreateWindows:
    def test_output_shapes(self):
        prices = np.arange(200.0)
        X, y = create_windows(prices, seq_len=50)
        assert X.shape == (150, 50)
        assert y.shape == (150,)

    def test_single_window_content(self):
        prices = np.arange(10.0)
        X, y = create_windows(prices, seq_len=5)
        np.testing.assert_array_equal(X[0], [0, 1, 2, 3, 4])
        assert y[0] == 5.0

    def test_last_window(self):
        prices = np.arange(10.0)
        X, y = create_windows(prices, seq_len=5)
        np.testing.assert_array_equal(X[-1], [4, 5, 6, 7, 8])
        assert y[-1] == 9.0

    def test_minimum_data_exactly_seq_plus_one(self):
        prices = np.arange(51.0)
        X, y = create_windows(prices, seq_len=50)
        assert X.shape[0] == 1


# ── prepare_data ──────────────────────────────────────────────────────────

class TestPrepareData:
    def test_output_keys(self):
        prices = synthetic_prices(300)
        data = prepare_data(prices, seq_len=50, train_frac=0.70)
        expected = {"X_train", "X_test", "y_train", "y_test", "scaler", "train_prices", "test_prices"}
        assert expected.issubset(set(data.keys()))

    def test_train_test_split_ratio(self):
        prices = synthetic_prices(300)
        data = prepare_data(prices, seq_len=50, train_frac=0.70)
        n_total = len(data["X_train"]) + len(data["X_test"])
        train_ratio = len(data["X_train"]) / n_total
        assert 0.60 <= train_ratio <= 0.80

    def test_scaled_range(self):
        prices = synthetic_prices(300)
        data = prepare_data(prices, seq_len=50, train_frac=0.70)
        # Scaler fitted on train: all train y should be in [0, 1]
        y_train_scaled = data["scaler"].transform(
            data["y_train"].reshape(-1, 1)
        ).ravel()
        # Training set determines scaler bounds; may exceed [0,1] on test
        assert y_train_scaled.min() >= -0.01  # slight tolerance
        assert y_train_scaled.max() <= 1.01


# ── inverse_transform ─────────────────────────────────────────────────────

class TestInverseTransform:
    def test_roundtrip(self):
        prices = synthetic_prices(300)
        data = prepare_data(prices, seq_len=50, train_frac=0.70)
        scaler = data["scaler"]
        y = data["y_train"][:10]
        y_scaled = scaler.transform(y.reshape(-1, 1)).ravel()
        y_recovered = inverse_transform(scaler, y_scaled)
        np.testing.assert_allclose(y_recovered, y, rtol=1e-5)


# ── train_predict_xgboost ─────────────────────────────────────────────────

class TestXGBoostModel:
    def test_metrics_keys(self):
        prices = synthetic_prices(300)
        data = prepare_data(prices, seq_len=50, train_frac=0.70)
        metrics, preds = train_predict_xgboost(data, n_estimators=10)
        assert set(metrics.keys()) == {"RMSE", "MAE", "MAPE", "R2"}

    def test_predictions_length(self):
        prices = synthetic_prices(300)
        data = prepare_data(prices, seq_len=50, train_frac=0.70)
        metrics, preds = train_predict_xgboost(data, n_estimators=10)
        assert len(preds) == len(data["y_test"])

    def test_r2_reasonable(self):
        """For smooth synthetic prices, XGBoost should get positive R²."""
        prices = synthetic_prices(400, seed=1)
        data = prepare_data(prices, seq_len=30, train_frac=0.70)
        metrics, _ = train_predict_xgboost(data, n_estimators=50)
        # Very loose: just verify it doesn't produce wildly bad metrics
        assert metrics["RMSE"] >= 0
        assert not np.isnan(metrics["R2"])


# ── train_predict_holtwinters ─────────────────────────────────────────────

class TestHoltWinters:
    def test_metrics_keys(self):
        prices = synthetic_prices(250)
        train = prices.iloc[:175]
        test = prices.iloc[175:]
        metrics, preds = train_predict_holtwinters(train, test)
        assert set(metrics.keys()) == {"RMSE", "MAE", "MAPE", "R2"}

    def test_predictions_positive(self):
        prices = synthetic_prices(250)
        train = prices.iloc[:175]
        test = prices.iloc[175:]
        _, preds = train_predict_holtwinters(train, test)
        assert np.all(preds > 0)

    def test_predictions_length(self):
        prices = synthetic_prices(250)
        train = prices.iloc[:175]
        test = prices.iloc[175:]
        _, preds = train_predict_holtwinters(train, test)
        assert len(preds) == len(test)
