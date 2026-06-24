"""Tests for src/streak_analysis.py (exp_1)."""
import numpy as np
import pandas as pd
import pytest
from src.streak_analysis import (
    compute_mi,
    label_direction,
    identify_streaks,
    build_freq_table,
    determine_un,
    compute_percentile_thresholds,
    run_streak_analysis,
)


# ── Fixtures ──────────────────────────────────────────────────────────────

def make_prices(values):
    dates = pd.date_range("2020-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=dates, dtype=np.float64)


def synthetic_prices(n: int = 500, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    returns = 1.0 + rng.normal(0.0003, 0.015, n)
    prices = 100.0 * np.cumprod(returns)
    return make_prices(prices)


# ── compute_mi ────────────────────────────────────────────────────────────

class TestComputeMi:
    def test_first_value_is_nan(self):
        prices = make_prices([100.0, 105.0, 103.0])
        mi = compute_mi(prices)
        assert np.isnan(mi.iloc[0])

    def test_formula_denominator_is_current(self):
        # M_i = (p_i - p_{i-1}) / p_i
        prices = make_prices([100.0, 110.0])
        mi = compute_mi(prices)
        expected = (110.0 - 100.0) / 110.0
        assert abs(mi.iloc[1] - expected) < 1e-12

    def test_length(self):
        prices = synthetic_prices(200)
        mi = compute_mi(prices)
        assert len(mi) == 200

    def test_positive_change_positive_mi(self):
        prices = make_prices([100.0, 150.0])
        mi = compute_mi(prices)
        assert mi.iloc[1] > 0

    def test_negative_change_negative_mi(self):
        prices = make_prices([150.0, 100.0])
        mi = compute_mi(prices)
        assert mi.iloc[1] < 0

    def test_no_change_zero_mi(self):
        prices = make_prices([100.0, 100.0])
        mi = compute_mi(prices)
        assert mi.iloc[1] == pytest.approx(0.0)


# ── label_direction ───────────────────────────────────────────────────────

class TestLabelDirection:
    def test_positive_is_rise(self):
        prices = make_prices([100.0, 110.0, 108.0])
        mi = compute_mi(prices)
        d = label_direction(mi)
        assert d.iloc[0] == 1   # 110 > 100 → rise
        assert d.iloc[1] == -1  # 108 < 110 → fall

    def test_zero_mi_labeled_rise(self):
        prices = make_prices([100.0, 100.0])
        mi = compute_mi(prices)
        d = label_direction(mi)
        assert d.iloc[0] == 1  # zero → RISE

    def test_output_values_only_plus_minus_one(self):
        prices = synthetic_prices(300)
        mi = compute_mi(prices)
        d = label_direction(mi)
        assert set(d.values).issubset({1, -1})

    def test_length_drops_nan(self):
        prices = synthetic_prices(200)
        mi = compute_mi(prices)
        d = label_direction(mi)
        assert len(d) == 199  # first NaN dropped


# ── identify_streaks ──────────────────────────────────────────────────────

class TestIdentifyStreaks:
    def test_known_sequence(self):
        # +1, +1, -1, -1, -1, +1 → rise of 2, fall of 3, rise of 1
        seq = [1, 1, -1, -1, -1, 1]
        d = pd.Series(seq)
        rises, falls = identify_streaks(d)
        assert rises == [2, 1]
        assert falls == [3]

    def test_single_element(self):
        d = pd.Series([1])
        rises, falls = identify_streaks(d)
        assert rises == [1]
        assert falls == []

    def test_all_rises(self):
        d = pd.Series([1] * 10)
        rises, falls = identify_streaks(d)
        assert rises == [10]
        assert falls == []

    def test_all_falls(self):
        d = pd.Series([-1] * 7)
        rises, falls = identify_streaks(d)
        assert rises == []
        assert falls == [7]

    def test_alternating(self):
        d = pd.Series([1, -1, 1, -1])
        rises, falls = identify_streaks(d)
        assert rises == [1, 1]
        assert falls == [1, 1]

    def test_no_streaks_longer_than_series(self):
        prices = synthetic_prices(500)
        mi = compute_mi(prices)
        d = label_direction(mi)
        rises, falls = identify_streaks(d)
        assert max(rises + falls) <= len(d)


# ── build_freq_table ──────────────────────────────────────────────────────

class TestBuildFreqTable:
    def test_empty_input(self):
        df = build_freq_table([])
        assert df.empty

    def test_columns(self):
        df = build_freq_table([1, 2, 1, 3])
        assert set(df.columns) == {"streak_length", "count", "frequency",
                                   "cumulative_frequency"}

    def test_frequency_sums_to_one(self):
        df = build_freq_table([1, 1, 2, 3, 1, 2])
        assert abs(df["frequency"].sum() - 1.0) < 1e-10

    def test_cumulative_frequency_ends_at_one(self):
        df = build_freq_table([1, 2, 1, 4, 1])
        assert abs(df["cumulative_frequency"].iloc[-1] - 1.0) < 1e-10

    def test_cumulative_is_monotone(self):
        df = build_freq_table([1, 1, 2, 3, 1, 2, 3, 4])
        diffs = np.diff(df["cumulative_frequency"].values)
        assert np.all(diffs >= -1e-12)

    def test_counts_correct(self):
        df = build_freq_table([1, 1, 1, 2, 3])
        row1 = df[df["streak_length"] == 1].iloc[0]
        assert row1["count"] == 3
        assert row1["frequency"] == pytest.approx(3 / 5)


# ── determine_un ─────────────────────────────────────────────────────────

class TestDetermineUn:
    def test_empty_table_returns_one(self):
        from src.streak_analysis import build_freq_table
        df = build_freq_table([])
        assert determine_un(df) == 1

    def test_90_pct_threshold(self):
        # streak lengths: lots of 1s, a few 2s, one 3
        lengths = [1] * 80 + [2] * 15 + [3] * 5
        df = build_freq_table(lengths)
        un = determine_un(df, threshold=0.90)
        # cumulative at j=1: 0.80, at j=2: 0.95 → u_n = 2
        assert un == 2

    def test_returns_integer(self):
        df = build_freq_table([1, 2, 3, 1, 2, 1])
        assert isinstance(determine_un(df), int)


# ── compute_percentile_thresholds ─────────────────────────────────────────

class TestComputePercentileThresholds:
    def test_returns_correct_keys(self):
        prices = synthetic_prices(500)
        mi = compute_mi(prices)
        t = compute_percentile_thresholds(mi)
        assert set(t.keys()) == {"M_u0.9", "M_u0.5", "M_d0.1"}

    def test_m_u09_positive(self):
        prices = synthetic_prices(500)
        mi = compute_mi(prices)
        t = compute_percentile_thresholds(mi)
        assert t["M_u0.9"] > 0

    def test_m_u05_positive(self):
        prices = synthetic_prices(500)
        mi = compute_mi(prices)
        t = compute_percentile_thresholds(mi)
        assert t["M_u0.5"] > 0

    def test_m_d01_negative(self):
        prices = synthetic_prices(500)
        mi = compute_mi(prices)
        t = compute_percentile_thresholds(mi)
        assert t["M_d0.1"] < 0

    def test_m_u09_greater_than_m_u05(self):
        prices = synthetic_prices(500)
        mi = compute_mi(prices)
        t = compute_percentile_thresholds(mi)
        assert t["M_u0.9"] > t["M_u0.5"]

    def test_m_u05_in_expected_range_for_gold_like(self):
        # Gold-like: ~0.3%–0.6% median daily gain on rise days
        prices = synthetic_prices(2000, seed=7)
        mi = compute_mi(prices)
        t = compute_percentile_thresholds(mi)
        # Broad sanity check for synthetic data
        assert 0 < t["M_u0.5"] < 0.20


# ── run_streak_analysis ───────────────────────────────────────────────────

class TestRunStreakAnalysis:
    def test_run_returns_all_keys(self):
        prices = synthetic_prices(500)
        res = run_streak_analysis(prices, "test")
        expected_keys = {
            "mi", "direction", "rise_lengths", "fall_lengths",
            "rise_freq", "fall_freq", "u_n_rise", "u_n_fall", "u_n",
            "M_u0.9", "M_u0.5", "M_d0.1",
            "total_rise_streaks", "total_fall_streaks",
            "max_rise_streak", "max_fall_streak",
        }
        assert expected_keys.issubset(set(res.keys()))

    def test_u_n_positive_integer(self):
        prices = synthetic_prices(500)
        res = run_streak_analysis(prices, "test")
        assert isinstance(res["u_n"], int)
        assert res["u_n"] >= 1

    def test_u_n_rise_fall_consistent(self):
        prices = synthetic_prices(1000)
        res = run_streak_analysis(prices, "test")
        assert res["u_n"] == max(res["u_n_rise"], res["u_n_fall"])

    def test_short_series(self):
        prices = synthetic_prices(60)
        res = run_streak_analysis(prices, "short")
        assert res["u_n"] >= 1

    def test_u_n_expected_range_financial_assets(self):
        # For random walk-like data, u_n should typically be in 2-10
        prices = synthetic_prices(2000)
        res = run_streak_analysis(prices, "synth")
        assert 1 <= res["u_n"] <= 15

    def test_percentile_monotone(self):
        prices = synthetic_prices(1000)
        res = run_streak_analysis(prices, "test")
        assert res["M_u0.9"] > res["M_u0.5"] > 0
        assert res["M_d0.1"] < 0
