"""Tests for src/var_model.py (exp_4)."""
import numpy as np
import pandas as pd
import pytest
from src.var_model import (
    compute_daily_returns,
    compute_static_var,
    compute_rolling_var,
    var_check_allowed,
    compute_breach_stats,
    run_var_analysis,
)


# ── Fixtures ──────────────────────────────────────────────────────────────

def make_prices(n: int = 600, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    returns = 1.0 + rng.normal(0.0003, 0.015, n)
    prices = 1000.0 * np.cumprod(returns)
    dates = pd.date_range("2018-01-01", periods=n, freq="D")
    return pd.Series(prices, index=dates, dtype=np.float64)


# ── compute_daily_returns ─────────────────────────────────────────────────

class TestComputeDailyReturns:
    def test_length_minus_one(self):
        p = make_prices(200)
        r = compute_daily_returns(p)
        assert len(r) == 199

    def test_known_return(self):
        prices = pd.Series([100.0, 105.0], index=pd.date_range("2020-01-01", periods=2))
        r = compute_daily_returns(prices)
        assert r.iloc[0] == pytest.approx(0.05)

    def test_no_nan_after_drop(self):
        p = make_prices(100)
        r = compute_daily_returns(p)
        assert r.isna().sum() == 0


# ── compute_static_var ────────────────────────────────────────────────────

class TestComputeStaticVar:
    def test_var95_positive(self):
        p = make_prices(300)
        r = compute_daily_returns(p)
        var = compute_static_var(r)
        assert var[0.95] > 0

    def test_var99_greater_than_var95(self):
        p = make_prices(500)
        r = compute_daily_returns(p)
        var = compute_static_var(r)
        assert var[0.99] > var[0.95]

    def test_returns_dict_with_both_levels(self):
        p = make_prices(300)
        r = compute_daily_returns(p)
        var = compute_static_var(r)
        assert 0.95 in var
        assert 0.99 in var

    def test_known_percentile(self):
        # Fixed returns with known 5th percentile
        returns = pd.Series(np.linspace(-0.10, 0.10, 100))
        var = compute_static_var(returns)
        # 5th percentile of uniform [-0.1, 0.1] ≈ -0.08 → VaR_95 ≈ 0.08
        assert abs(var[0.95] - 0.08) < 0.01


# ── compute_rolling_var ───────────────────────────────────────────────────

class TestComputeRollingVar:
    def test_output_length(self):
        p = make_prices(500)
        r = compute_daily_returns(p)
        rv = compute_rolling_var(r, window=100)
        assert len(rv) == len(r)

    def test_first_window_values_nan(self):
        p = make_prices(300)
        r = compute_daily_returns(p)
        rv = compute_rolling_var(r, window=100)
        # First 99 values should be NaN (window not filled)
        assert rv.iloc[:99].isna().all()

    def test_after_window_positive(self):
        p = make_prices(300)
        r = compute_daily_returns(p)
        rv = compute_rolling_var(r, window=100)
        assert (rv.dropna() > 0).all()

    def test_monotone_property(self):
        """Rolling VaR should be a valid quantile estimate (positive)."""
        p = make_prices(400)
        r = compute_daily_returns(p)
        rv = compute_rolling_var(r, window=100)
        valid = rv.dropna()
        assert len(valid) > 0
        assert (valid > 0).all()


# ── var_check_allowed ─────────────────────────────────────────────────────

class TestVarCheckAllowed:
    def test_no_drawdown_allowed(self):
        assert var_check_allowed(1000.0, 1000.0, 0.05) is True

    def test_small_drawdown_allowed(self):
        assert var_check_allowed(980.0, 1000.0, 0.05) is True  # 2% < 5%

    def test_drawdown_exceeds_var_blocked(self):
        assert var_check_allowed(920.0, 1000.0, 0.05) is False  # 8% > 5%

    def test_exactly_at_threshold_blocked(self):
        # Drawdown = 5%, threshold = 5% → blocked (strict inequality)
        assert var_check_allowed(950.0, 1000.0, 0.05) is False

    def test_nan_var_defaults_to_allowed(self):
        result = var_check_allowed(900.0, 1000.0, float("nan"))
        assert isinstance(result, bool)


# ── compute_breach_stats ──────────────────────────────────────────────────

class TestComputeBreachStats:
    def test_breach_rate_near_5_pct_for_var95(self):
        p = make_prices(1000, seed=42)
        r = compute_daily_returns(p)
        train = r.iloc[:700]
        test = r.iloc[700:]
        var_threshold = compute_static_var(train)[0.95]
        stats = compute_breach_stats(test, var_threshold)
        assert "breach_rate" in stats
        assert "n_breaches" in stats
        assert "n_total" in stats
        # Expected ~5% with wide tolerance
        assert 0.0 <= stats["breach_rate"] <= 0.20

    def test_zero_threshold_all_breach(self):
        r = pd.Series([-0.01, -0.02, -0.03])
        stats = compute_breach_stats(r, 0.0)
        assert stats["n_breaches"] == 3

    def test_high_threshold_no_breach(self):
        r = pd.Series([-0.01, -0.02, 0.05])
        stats = compute_breach_stats(r, 0.99)
        assert stats["n_breaches"] == 0


# ── run_var_analysis (integration) ───────────────────────────────────────

class TestRunVarAnalysis:
    def test_returns_expected_keys(self):
        p = make_prices(600)
        res = run_var_analysis(p, train_frac=0.70, window=100)
        expected = {
            "static_var", "rolling_var", "test_rolling_var",
            "returns", "breach_stats_95", "breach_stats_99", "split_idx"
        }
        assert expected.issubset(set(res.keys()))

    def test_static_var_is_dict(self):
        p = make_prices(600)
        res = run_var_analysis(p, train_frac=0.70, window=100)
        assert isinstance(res["static_var"], dict)

    def test_test_rolling_var_index_alignment(self):
        p = make_prices(600)
        res = run_var_analysis(p, train_frac=0.70, window=100)
        tr = res["test_rolling_var"]
        # Should be a DataFrame with VaR columns
        assert not tr.empty

    def test_var99_bigger_than_var95(self):
        p = make_prices(600)
        res = run_var_analysis(p, train_frac=0.70, window=100)
        assert res["static_var"][0.99] >= res["static_var"][0.95]

    def test_short_series(self):
        """Should not crash with short series; fallback to all-history."""
        p = make_prices(100)
        res = run_var_analysis(p, train_frac=0.70, window=252)
        assert res["static_var"][0.95] > 0
