"""Tests for src/position_sizing.py (exp_2)."""
import numpy as np
import pytest
from src.position_sizing import (
    compute_position_sizes,
    fit_exponential,
    normalize_to_capital,
    compute_y_i,
)

# ── Shared test parameters ────────────────────────────────────────────────
# Only the parameters compute_position_sizes actually accepts (no PRO)
GOLD_PS = dict(u_n=5, M_u05=0.0041, M_d01=-0.0082, a_pct=0.010)
BTC_PS  = dict(u_n=5, M_u05=0.030,  M_d01=-0.060,  a_pct=0.025)

# Full parameters for compute_y_i (adds PRO)
GOLD_YI = dict(u_n=5, M_u05=0.0041, M_d01=-0.0082, a_pct=0.010, PRO=500.0)
BTC_YI  = dict(u_n=5, M_u05=0.030,  M_d01=-0.060,  a_pct=0.025, PRO=500.0)


# ── compute_position_sizes ────────────────────────────────────────────────

class TestComputePositionSizes:
    def test_first_element_is_one(self):
        p = compute_position_sizes(**GOLD_PS)
        assert p[0] == pytest.approx(1.0)

    def test_all_positive(self):
        p = compute_position_sizes(**GOLD_PS)
        assert all(v > 0 for v in p), "All position sizes must be positive"

    def test_length_equals_u_n(self):
        p = compute_position_sizes(**GOLD_PS)
        assert len(p) == GOLD_PS["u_n"]

    def test_monotone_increasing(self):
        p = compute_position_sizes(**GOLD_PS)
        assert np.all(np.diff(p) > 0), "Position sizes must be strictly increasing"

    def test_monotone_btc(self):
        p = compute_position_sizes(**BTC_PS)
        assert np.all(np.diff(p) > 0)

    def test_u_n_1_single_position(self):
        p = compute_position_sizes(u_n=1, M_u05=0.004, M_d01=-0.008, a_pct=0.01)
        assert len(p) == 1
        assert p[0] == pytest.approx(1.0)

    def test_larger_loss_ratio_gives_faster_growth(self):
        p_low  = compute_position_sizes(u_n=5, M_u05=0.02, M_d01=-0.01, a_pct=0.0)
        p_high = compute_position_sizes(u_n=5, M_u05=0.02, M_d01=-0.04, a_pct=0.0)
        ratio_low  = p_low[-1] / p_low[0]
        ratio_high = p_high[-1] / p_high[0]
        assert ratio_high > ratio_low

    def test_zero_commission_still_valid(self):
        p = compute_position_sizes(u_n=5, M_u05=0.004, M_d01=-0.008, a_pct=0.0)
        assert all(v > 0 for v in p)


# ── fit_exponential ───────────────────────────────────────────────────────
# fit_exponential returns (s_i, alpha, beta, r2) — 4 values

class TestFitExponential:
    def test_returns_four_items(self):
        p = compute_position_sizes(**GOLD_PS)
        result = fit_exponential(p)
        assert len(result) == 4

    def test_r_squared_high(self):
        p = compute_position_sizes(**GOLD_PS)
        s_i, alpha, beta, r2 = fit_exponential(p)
        assert r2 > 0.99, f"R² should exceed 0.99, got {r2:.4f}"

    def test_s_i_positive(self):
        p = compute_position_sizes(**GOLD_PS)
        s_i, _, _, _ = fit_exponential(p)
        assert np.all(s_i > 0)

    def test_s_i_monotone_increasing(self):
        p = compute_position_sizes(**GOLD_PS)
        s_i, _, _, _ = fit_exponential(p)
        assert np.all(np.diff(s_i) > 0)

    def test_beta_positive(self):
        p = compute_position_sizes(**GOLD_PS)
        _, _, beta, _ = fit_exponential(p)
        assert beta > 0, "Exponential growth implies positive beta"


# ── normalize_to_capital ──────────────────────────────────────────────────

class TestNormalizeToCapital:
    def test_sum_equals_pro(self):
        s_i = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
        y_i = normalize_to_capital(s_i, 500.0)
        assert abs(np.sum(y_i) - 500.0) < 1e-6

    def test_proportions_preserved(self):
        s_i = np.array([1.0, 3.0, 9.0])
        y_i = normalize_to_capital(s_i, 100.0)
        np.testing.assert_allclose(y_i / y_i[0], s_i / s_i[0], rtol=1e-8)

    def test_monotone_if_s_i_monotone(self):
        s_i = np.array([1.0, 2.0, 4.0, 8.0])
        y_i = normalize_to_capital(s_i, 500.0)
        assert np.all(np.diff(y_i) > 0)

    def test_all_positive(self):
        s_i = np.array([0.5, 1.5, 4.5])
        y_i = normalize_to_capital(s_i, 200.0)
        assert np.all(y_i > 0)


# ── compute_y_i (full pipeline) ───────────────────────────────────────────

class TestComputeYI:
    def test_sum_equals_pro(self):
        y_i, meta = compute_y_i(**GOLD_YI)
        assert abs(np.sum(y_i) - GOLD_YI["PRO"]) < 1e-6

    def test_length(self):
        y_i, _ = compute_y_i(**GOLD_YI)
        assert len(y_i) == GOLD_YI["u_n"]

    def test_monotone_increasing(self):
        y_i, _ = compute_y_i(**GOLD_YI)
        assert np.all(np.diff(y_i) > 0)

    def test_all_positive(self):
        y_i, _ = compute_y_i(**GOLD_YI)
        assert np.all(y_i > 0)

    def test_r2_in_meta(self):
        _, meta = compute_y_i(**GOLD_YI)
        assert "r2" in meta
        assert meta["r2"] > 0.99

    def test_btc_params(self):
        y_i, meta = compute_y_i(**BTC_YI)
        assert abs(np.sum(y_i) - BTC_YI["PRO"]) < 1e-6
        assert len(y_i) == BTC_YI["u_n"]
        assert np.all(np.diff(y_i) > 0)

    def test_geometric_ratio_approximately_constant(self):
        y_i, _ = compute_y_i(**GOLD_YI)
        ratios = y_i[1:] / y_i[:-1]
        cv = ratios.std() / ratios.mean()
        assert cv < 0.25, f"Ratio not approximately constant, CV={cv:.4f}"

    def test_sensitivity_to_commission(self):
        y1, _ = compute_y_i(5, 0.004, -0.008, 0.002, 500)
        y2, _ = compute_y_i(5, 0.004, -0.008, 0.010, 500)
        assert abs(np.sum(y1) - 500) < 1e-6
        assert abs(np.sum(y2) - 500) < 1e-6

    def test_u_n_1_single_level(self):
        y_i, _ = compute_y_i(u_n=1, M_u05=0.004, M_d01=-0.008, a_pct=0.01, PRO=500)
        assert len(y_i) == 1
        assert abs(y_i[0] - 500.0) < 1e-6

    def test_extreme_values(self):
        y_i, _ = compute_y_i(u_n=3, M_u05=0.001, M_d01=-0.050, a_pct=0.0, PRO=1000)
        assert len(y_i) == 3
        assert abs(np.sum(y_i) - 1000) < 1e-6
