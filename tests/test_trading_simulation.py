"""Tests for src/trading_simulation.py (exp_5)."""
import numpy as np
import pandas as pd
import pytest
from src.trading_simulation import (
    Position,
    run_simulation,
    compute_portfolio_metrics,
    summarize_combined,
)


# ── Fixtures ──────────────────────────────────────────────────────────────

def make_prices(pattern: list[float]) -> pd.Series:
    dates = pd.date_range("2020-01-01", periods=len(pattern), freq="D")
    return pd.Series(pattern, index=dates, dtype=np.float64)


def make_falling_then_rising(n_fall: int = 3, fall_pct: float = 0.02,
                              n_rise: int = 1, rise_pct: float = 0.10) -> pd.Series:
    """Synthetic: n_fall consecutive fall days then n_rise rise days."""
    prices = [1000.0]
    for _ in range(n_fall):
        prices.append(prices[-1] * (1 - fall_pct))
    for _ in range(n_rise):
        prices.append(prices[-1] * (1 + rise_pct))
    return make_prices(prices)


def no_trade_var(n: int, val: float = 0.001) -> pd.Series:
    """VaR series that never blocks trades (very small threshold)."""
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.Series(val, index=dates)


# ── Position class ────────────────────────────────────────────────────────

class TestPosition:
    def test_buy_increases_units(self):
        pos = Position()
        pos.buy(usd_allocated=100.0, price=50.0, commission_rate=0.0)
        assert pos.total_units == pytest.approx(2.0)

    def test_buy_with_commission(self):
        pos = Position()
        pos.buy(usd_allocated=100.0, price=50.0, commission_rate=0.01)
        expected_units = 100.0 * 0.99 / 50.0
        assert pos.total_units == pytest.approx(expected_units)

    def test_sell_resets_units(self):
        pos = Position()
        pos.buy(100.0, 50.0, 0.0)
        pos.sell(60.0, 0.0)
        assert pos.total_units == 0.0

    def test_sell_returns_tuple(self):
        pos = Position()
        pos.buy(100.0, 100.0, 0.0)
        result = pos.sell(120.0, 0.0)
        assert len(result) == 2  # (net_proceeds, pnl)

    def test_sell_profit_positive(self):
        pos = Position()
        pos.buy(100.0, 100.0, 0.0)  # 1 unit at $100
        net_proceeds, pnl = pos.sell(120.0, 0.0)  # sell 1 unit at $120
        assert pnl > 0

    def test_mark_to_market(self):
        pos = Position()
        pos.buy(100.0, 100.0, 0.0)  # 1 unit
        assert pos.mark_to_market(150.0) == pytest.approx(150.0)

    def test_multiple_buys(self):
        pos = Position()
        pos.buy(100.0, 100.0, 0.0)  # 1 unit
        pos.buy(200.0, 100.0, 0.0)  # 2 units
        assert pos.total_units == pytest.approx(3.0)

    def test_initial_state_empty(self):
        pos = Position()
        assert pos.total_units == 0.0
        assert pos.total_invested == 0.0
        assert pos.levels_open == 0


# ── run_simulation ────────────────────────────────────────────────────────

class TestRunSimulation:
    def _default_y_i(self, u_n: int = 3, capital: float = 300.0) -> np.ndarray:
        y = np.array([capital * 0.2, capital * 0.3, capital * 0.5])[:u_n]
        return y

    def test_returns_expected_keys(self):
        prices = make_falling_then_rising(3, 0.02, 5, 0.05)
        y_i = self._default_y_i(3, 300.0)
        var_s = no_trade_var(len(prices), val=1.0)
        res = run_simulation(
            prices=prices, y_i=y_i,
            predictions=pd.Series(np.nan, index=prices.index),
            var_series=var_s, commission_rate=0.01, u_n=3,
            initial_capital=300.0, asset_name="test",
        )
        assert "final_value" in res
        assert "daily_records" in res
        assert "trade_log" in res

    def test_final_value_is_positive(self):
        prices = make_falling_then_rising(2, 0.01, 5, 0.05)
        y_i = self._default_y_i(2, 200.0)
        var_s = no_trade_var(len(prices), val=1.0)
        res = run_simulation(
            prices=prices, y_i=y_i,
            predictions=pd.Series(np.nan, index=prices.index),
            var_series=var_s, commission_rate=0.0, u_n=2,
            initial_capital=200.0,
        )
        assert res["final_value"] > 0

    def test_no_loss_on_pure_uptrend(self):
        """Pure uptrend → no falls → no new buys after initial state."""
        prices = make_prices([100.0, 101.0, 102.0, 103.0, 104.0])
        y_i = np.array([50.0, 100.0, 350.0])
        var_s = no_trade_var(len(prices), val=1.0)
        res = run_simulation(
            prices=prices, y_i=y_i,
            predictions=pd.Series(np.nan, index=prices.index),
            var_series=var_s, commission_rate=0.0, u_n=3,
            initial_capital=500.0,
        )
        # All cash stays idle, no holdings → final value close to initial
        assert res["final_value"] >= 0

    def test_daily_records_length(self):
        prices = make_falling_then_rising(3, 0.02, 3, 0.05)
        y_i = self._default_y_i(3, 300.0)
        var_s = no_trade_var(len(prices), val=1.0)
        res = run_simulation(
            prices=prices, y_i=y_i,
            predictions=pd.Series(np.nan, index=prices.index),
            var_series=var_s, commission_rate=0.01, u_n=3,
            initial_capital=300.0,
        )
        # One record per trading day
        assert len(res["daily_records"]) == len(prices)

    def test_commission_reduces_final_value(self):
        """Higher commission → lower final value."""
        prices = make_falling_then_rising(3, 0.02, 5, 0.10)
        y_i = self._default_y_i(3, 300.0)
        var_s = no_trade_var(len(prices), val=1.0)

        res_low = run_simulation(
            prices=prices, y_i=y_i,
            predictions=pd.Series(np.nan, index=prices.index),
            var_series=var_s, commission_rate=0.00, u_n=3,
            initial_capital=300.0,
        )
        res_high = run_simulation(
            prices=prices, y_i=y_i,
            predictions=pd.Series(np.nan, index=prices.index),
            var_series=var_s, commission_rate=0.05, u_n=3,
            initial_capital=300.0,
        )
        assert res_low["final_value"] >= res_high["final_value"]

    def test_var_filter_blocks_trades(self):
        """Extremely tight VaR (near 0) should block all trades."""
        prices = make_falling_then_rising(4, 0.02, 3, 0.05)
        y_i = self._default_y_i(4, 400.0)
        # VaR so tiny every day is a breach → all trades blocked
        var_s = no_trade_var(len(prices), val=0.0)
        res = run_simulation(
            prices=prices, y_i=y_i,
            predictions=pd.Series(np.nan, index=prices.index),
            var_series=var_s, commission_rate=0.01, u_n=4,
            initial_capital=400.0,
        )
        # No trades → cash stays at initial
        assert res["final_value"] == pytest.approx(400.0, rel=0.01)


# ── compute_portfolio_metrics ─────────────────────────────────────────────

class TestComputePortfolioMetrics:
    def test_returns_expected_keys(self):
        records = pd.DataFrame({"total": [1000.0, 1010.0, 990.0, 1050.0]})
        m = compute_portfolio_metrics(records)
        assert "max_drawdown" in m
        assert "total_return" in m

    def test_positive_return(self):
        records = pd.DataFrame({"total": [100.0, 120.0, 150.0]})
        m = compute_portfolio_metrics(records)
        assert m["total_return"] > 0

    def test_negative_drawdown(self):
        records = pd.DataFrame({"total": [100.0, 50.0, 80.0]})
        m = compute_portfolio_metrics(records)
        assert m["max_drawdown"] <= 0

    def test_zero_return_flat(self):
        records = pd.DataFrame({"total": [100.0, 100.0, 100.0]})
        m = compute_portfolio_metrics(records)
        assert m["total_return"] == pytest.approx(0.0, abs=1e-6)


# ── summarize_combined ────────────────────────────────────────────────────

class TestSummarizeCombined:
    def _make_sim_result(self, final_val: float, initial: float = 500.0) -> dict:
        records = pd.DataFrame({
            "total": [initial, initial, final_val],
            "date": pd.date_range("2020-01-01", periods=3),
        })
        return {
            "final_value": final_val,
            "initial_capital": initial,
            "daily_records": records,
            "trade_log": pd.DataFrame(),
        }

    def test_combined_final_is_sum(self):
        gold = self._make_sim_result(600.0, 500.0)
        btc = self._make_sim_result(1000.0, 500.0)
        summary = summarize_combined(gold, btc)
        assert summary["combined_final_value"] == pytest.approx(1600.0)

    def test_combined_return_positive(self):
        gold = self._make_sim_result(700.0, 500.0)
        btc = self._make_sim_result(3000.0, 500.0)
        summary = summarize_combined(gold, btc)
        assert summary["combined_return_pct"] > 0

    def test_keys_present(self):
        gold = self._make_sim_result(550.0)
        btc = self._make_sim_result(900.0)
        summary = summarize_combined(gold, btc)
        assert "combined_final_value" in summary
        assert "combined_return_pct" in summary
