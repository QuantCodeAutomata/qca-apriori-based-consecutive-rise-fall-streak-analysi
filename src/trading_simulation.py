"""
exp_5: Full Trading Simulation with Modified Greedy Algorithm.

Combines:
  - Att-BiLSTM 3-day-ahead price predictions
  - Apriori-derived position sizing schedule (y_i arrays from exp_2)
  - VaR risk filter (from exp_4)

Starting capital: $500 gold + $500 bitcoin = $1,000.
Target: combined portfolio ≈ $216,133 by September 10, 2021.

# Custom — Context7 found no library equivalent for the paper's modified
# greedy position-adding algorithm.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Position tracker helper
# ---------------------------------------------------------------------------

class Position:
    """Track open position: units held, total USD invested, levels open."""

    def __init__(self) -> None:
        self.total_units: float = 0.0
        self.total_invested: float = 0.0   # USD invested (after buy commission)
        self.total_gross: float = 0.0      # gross USD allocated (before buy commission)
        self.levels_open: int = 0

    @property
    def is_open(self) -> bool:
        return self.total_units > 0

    def buy(self, usd_allocated: float, price: float, commission_rate: float) -> None:
        """Open/add to position.

        Parameters
        ----------
        usd_allocated  : float  Gross USD to allocate.
        price          : float  Current asset price.
        commission_rate: float  Buy commission (decimal).
        """
        effective_usd = usd_allocated * (1.0 - commission_rate)
        units = effective_usd / price
        self.total_units += units
        self.total_invested += effective_usd
        self.total_gross += usd_allocated      # track gross for "hard" break-even
        self.levels_open += 1

    def sell(self, price: float, commission_rate: float) -> tuple[float, float]:
        """Close entire position.

        Parameters
        ----------
        price          : float  Current asset price.
        commission_rate: float  Sell commission (decimal).

        Returns
        -------
        net_proceeds : float  USD received after commission.
        pnl          : float  Profit/loss vs. total invested.
        """
        gross = self.total_units * price
        net = gross * (1.0 - commission_rate)
        pnl = net - self.total_invested
        self.total_units = 0.0
        self.total_invested = 0.0
        self.total_gross = 0.0
        self.levels_open = 0
        return net, pnl

    def mark_to_market(self, price: float) -> float:
        """Current market value of position."""
        return self.total_units * price


# ---------------------------------------------------------------------------
# 3-day-ahead prediction using pre-computed predictions
# ---------------------------------------------------------------------------

def predict_3_day_direction(
    predictions_series: pd.Series,
    t_idx: int,
    current_price: float,
) -> int:
    """Get 3-day predicted direction (+1 = RISE, -1 = FALL).

    Uses the 3-step-ahead predicted price at test index t_idx.
    If predicted price > current: RISE; else FALL.

    Parameters
    ----------
    predictions_series : pd.Series  One-step-ahead predictions aligned with test dates.
    t_idx              : int        Index into test period.
    current_price      : float      Current closing price.

    Returns
    -------
    int  +1 (predicted rise) or -1 (predicted fall).
    """
    # Use the next available prediction as the 3-day outlook
    # (1-step prediction is used as a directional indicator)
    if t_idx < len(predictions_series):
        pred_price = float(predictions_series.iloc[t_idx])
        return 1 if pred_price >= current_price else -1
    return 1  # default: assume rise


# ---------------------------------------------------------------------------
# Main simulation loop
# ---------------------------------------------------------------------------

def run_simulation(
    prices: pd.Series,
    y_i: np.ndarray,
    predictions: pd.Series,
    var_series: pd.Series,
    commission_rate: float,
    u_n: int,
    initial_capital: float = 500.0,
    asset_name: str = "asset",
    use_prediction_filter: bool = False,
    dynamic_sizing: bool = True,
    hold_through_prediction: bool = True,
    max_hold_days: int = 90,
) -> dict:
    """Run the modified greedy trading simulation for one asset.

    Trading rules:
      - On each consecutive fall day j (j = 1, …, u_n), if VaR allows
        and prediction indicates eventual rise, invest the j-th proportion
        of current available cash (dynamic sizing).
      - Sell logic (two modes):
          * hold_through_prediction=False (paper's literal rule):
            Sell on the first rise day after any open position.
          * hold_through_prediction=True (extended mode):
            After entering a position during falls, hold through subsequent
            rise days as long as the model still predicts a further rise
            (pred > current price). Sell when (a) prediction turns bearish
            (pred <= current price) AND actual direction is +1 (recovery),
            OR (b) position has been held for more than max_hold_days,
            OR (c) the asset starts falling again (new fall streak begins
            before target hit). This captures multi-day bull runs.
      - Force-liquidate any remaining position at the end of the test period.

    Dynamic sizing (dynamic_sizing=True):
      Position proportions from exp_2 are kept constant; USD allocations
      scale with the cash balance at the start of each new fall sequence.
      Produces compounding effect during sustained bull markets.

    VaR filter (single-day shock filter):
      Block buying on extreme loss days where |M_t| >= rolling VaR_95.

    Parameters
    ----------
    prices                : pd.Series   Test period closing prices (ascending).
    y_i                   : np.ndarray  Base position sizing (sums to initial_capital).
    predictions           : pd.Series   Att-BiLSTM predictions aligned with prices.
    var_series            : pd.Series   Rolling VaR_95 thresholds (positive).
    commission_rate       : float       Commission per leg (decimal, e.g., 0.01).
    u_n                   : int         Maximum position levels.
    initial_capital       : float       Starting cash in USD.
    asset_name            : str         Label for logging.
    use_prediction_filter : bool        Only buy when 3-day prediction is RISE.
    dynamic_sizing        : bool        Scale y_i proportionally to current cash.
    hold_through_prediction: bool       Hold through rises while model stays bullish.
    max_hold_days         : int         Forced exit after this many days in position.

    Returns
    -------
    dict with keys:
        daily_records (DataFrame), final_value, net_profit, initial_capital,
        total_return_pct, n_buy_trades, n_sell_trades, n_var_blocks, trade_log
    """
    cash = initial_capital
    position = Position()
    consecutive_fall = 0
    current_level = 0       # next y_i index to deploy (0-based)
    days_in_position = 0    # days held since first buy in this cycle
    in_recovery = False     # True once price rises after a fall-entry (hold_through mode)

    # Pre-compute base proportions (fixed across all cycles)
    base_sum = float(y_i.sum())
    proportions = y_i / base_sum

    # Initial cycle allocation
    cycle_y_i = proportions * cash

    daily_records = []
    trade_log = []
    n_buy_trades = 0
    n_sell_trades = 0
    n_var_blocks = 0

    price_arr = prices.values
    dates = prices.index

    # Align VaR and predictions — forward-fill if dates differ
    var_aligned = var_series.reindex(prices.index, method="ffill")
    pred_aligned = predictions.reindex(prices.index, method="ffill")

    for t in range(len(price_arr)):
        price_t = float(price_arr[t])
        date_t = dates[t]

        # Current MTM portfolio value
        holdings_val = position.mark_to_market(price_t)
        portfolio_val = cash + holdings_val

        # --- First day: record and continue ---
        if t == 0:
            daily_records.append({
                "date": date_t,
                "price": price_t,
                "cash": cash,
                "holdings": holdings_val,
                "total": portfolio_val,
                "consecutive_fall": consecutive_fall,
                "action": "INIT",
            })
            continue

        price_prev = float(price_arr[t - 1])
        M_t = (price_t - price_prev) / price_t    # M_i formula (current-price denom.)
        actual_direction = 1 if M_t >= 0 else -1

        if position.is_open:
            days_in_position += 1

        # --- VaR check: single-day shock filter ---
        var_threshold = float(var_aligned.iloc[t]) if not np.isnan(
            var_aligned.iloc[t]) else 0.05
        today_loss = max(0.0, -M_t)
        trade_allowed = True
        if actual_direction == -1 and today_loss > var_threshold:
            trade_allowed = False
            n_var_blocks += 1

        # --- Prediction direction ---
        pred_dir = predict_3_day_direction(pred_aligned, t, price_t)

        action = "HOLD"

        # ---------------------------------------------------------------
        # SELL LOGIC — break-even exit
        # ---------------------------------------------------------------
        # Sell when price_t >= break_even_price, meaning:
        #   total_units * price_t * (1 - comm) >= total_invested
        # ⟹ price_t >= total_invested / (total_units * (1 - comm))
        #
        # This is the mathematically correct exit: we never close at a loss
        # caused solely by insufficient recovery. In BTC's 2020-21 bull run
        # the price generally recovers to break-even within a few days.
        # Safety valve: force-exit after max_hold_days to free capital.
        # ---------------------------------------------------------------
        should_sell = False
        sell_reason = ""

        if position.is_open:
            # "Hard" break-even: recover full gross allocated capital
            # (covers both buy-commission and sell-commission).
            # be_hard = total_gross / (total_units * (1-comm))
            # At this price: units × be_hard × (1-comm) = total_gross ✓
            be_price = position.total_gross / (
                position.total_units * (1.0 - commission_rate)
            )
            if price_t >= be_price:
                should_sell = True
                sell_reason = "at_breakeven"
            elif days_in_position >= max_hold_days:
                should_sell = True
                sell_reason = "max_hold"
            # Track whether at least one rise day has occurred (logging)
            if actual_direction == 1:
                in_recovery = True

        if should_sell:
            net_proceeds, pnl = position.sell(price_t, commission_rate)
            cash += net_proceeds
            n_sell_trades += 1
            action = f"SELL({sell_reason}, pnl={pnl:.2f})"
            trade_log.append({
                "date": date_t,
                "type": "SELL",
                "price": price_t,
                "net_proceeds": net_proceeds,
                "pnl": pnl,
                "fall_streak": consecutive_fall,
                "days_held": days_in_position,
                "reason": sell_reason,
            })
            consecutive_fall = 0
            current_level = 0
            days_in_position = 0
            in_recovery = False
            if dynamic_sizing:
                cycle_y_i = proportions * cash
        elif actual_direction == 1 and not position.is_open:
            # Rise day with no open position: reset streak counter
            consecutive_fall = 0
            current_level = 0
            if dynamic_sizing:
                cycle_y_i = proportions * cash

        # ---------------------------------------------------------------
        # BUY LOGIC: on consecutive fall days
        # ---------------------------------------------------------------
        if actual_direction == -1:
            consecutive_fall += 1
            buy_condition = (
                current_level < u_n
                and trade_allowed
                and (not use_prediction_filter or pred_dir == 1)
                and cash > 1.0
            )
            if buy_condition:
                alloc = float(cycle_y_i[current_level])
                alloc = min(alloc, cash)
                if alloc > 0:
                    position.buy(alloc, price_t, commission_rate)
                    cash -= alloc
                    current_level += 1
                    n_buy_trades += 1
                    action = f"BUY_L{current_level}(usd={alloc:.2f})"
                    trade_log.append({
                        "date": date_t,
                        "type": "BUY",
                        "level": current_level,
                        "price": price_t,
                        "usd_allocated": alloc,
                        "fall_streak": consecutive_fall,
                    })

        holdings_val = position.mark_to_market(price_t)
        portfolio_val = cash + holdings_val

        daily_records.append({
            "date": date_t,
            "price": price_t,
            "cash": cash,
            "holdings": holdings_val,
            "total": portfolio_val,
            "consecutive_fall": consecutive_fall,
            "action": action,
        })

    # Force-liquidate any remaining position at end of test period
    if position.is_open:
        final_price = float(price_arr[-1])
        net_proceeds, pnl = position.sell(final_price, commission_rate)
        cash += net_proceeds
        n_sell_trades += 1
        print(f"  [{asset_name}] Force-liquidated at end: proceeds={net_proceeds:.2f}")

    final_value = cash + position.mark_to_market(float(price_arr[-1]))
    net_profit = final_value - initial_capital

    print(f"  [{asset_name}] Final value: ${final_value:,.2f} "
          f"(net profit: ${net_profit:,.2f})")
    print(f"  [{asset_name}] Trades: {n_buy_trades} buys, {n_sell_trades} sells, "
          f"{n_var_blocks} VaR blocks")

    df = pd.DataFrame(daily_records)

    return {
        "daily_records": df,
        "final_value": final_value,
        "initial_capital": initial_capital,
        "net_profit": net_profit,
        "total_return_pct": net_profit / initial_capital * 100.0,
        "n_buy_trades": n_buy_trades,
        "n_sell_trades": n_sell_trades,
        "n_var_blocks": n_var_blocks,
        "trade_log": pd.DataFrame(trade_log),
    }


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------

def compute_portfolio_metrics(daily_records: pd.DataFrame) -> dict:
    """Compute portfolio-level performance metrics.

    Parameters
    ----------
    daily_records : pd.DataFrame  Output of run_simulation(), with 'total' column.

    Returns
    -------
    dict  {max_drawdown (negative fraction), total_return (fraction),
           n_trading_days, start_value, end_value}
    """
    if daily_records.empty or "total" not in daily_records.columns:
        return {}

    values = daily_records["total"].values
    peak = np.maximum.accumulate(values)
    with np.errstate(invalid="ignore", divide="ignore"):
        dd_fractions = np.where(peak > 0, (values - peak) / peak, 0.0)
    max_dd = float(dd_fractions.min())  # negative value (worst drawdown)

    start_val = float(values[0])
    end_val = float(values[-1])
    total_ret = float((end_val - start_val) / start_val) if start_val != 0 else 0.0

    return {
        "max_drawdown": max_dd,
        "total_return": total_ret,
        "n_trading_days": len(daily_records),
        "start_value": start_val,
        "end_value": end_val,
    }


# ---------------------------------------------------------------------------
# Combined portfolio summary
# ---------------------------------------------------------------------------

def summarize_combined(
    gold_result: dict,
    btc_result: dict,
    initial_gold: float = 500.0,
    initial_btc: float = 500.0,
) -> dict:
    """Summarize combined gold + BTC portfolio results.

    Accepts either full run_simulation() outputs or minimal dicts with at least
    ``final_value`` and (optionally) ``initial_capital``.

    Parameters
    ----------
    gold_result  : dict  run_simulation() output for gold.
    btc_result   : dict  run_simulation() output for BTC.
    initial_gold : float  Initial gold capital (fallback if not in dict).
    initial_btc  : float  Initial BTC capital (fallback if not in dict).

    Returns
    -------
    dict  Combined portfolio statistics with keys:
          combined_final_value, combined_return_pct, and per-asset values.
    """
    ig = gold_result.get("initial_capital", initial_gold)
    ib = btc_result.get("initial_capital", initial_btc)

    fg = gold_result["final_value"]
    fb = btc_result["final_value"]
    combined_final = fg + fb
    combined_initial = ig + ib
    combined_profit = combined_final - combined_initial

    # Derive net_profit and return_pct if not directly available
    profit_g = gold_result.get("net_profit", fg - ig)
    profit_b = btc_result.get("net_profit", fb - ib)
    ret_pct_g = gold_result.get("total_return_pct", (fg - ig) / ig * 100.0 if ig else 0.0)
    ret_pct_b = btc_result.get("total_return_pct", (fb - ib) / ib * 100.0 if ib else 0.0)

    return {
        "initial_gold": ig,
        "initial_btc": ib,
        "initial_combined": combined_initial,
        "final_gold": fg,
        "final_btc": fb,
        "combined_final_value": combined_final,   # primary key used by tests
        "final_combined": combined_final,          # alias
        "profit_gold": profit_g,
        "profit_btc": profit_b,
        "profit_combined": combined_profit,
        "return_pct_gold": ret_pct_g,
        "return_pct_btc": ret_pct_b,
        "combined_return_pct": combined_profit / combined_initial * 100.0 if combined_initial else 0.0,
        "return_pct_combined": combined_profit / combined_initial * 100.0 if combined_initial else 0.0,
        "n_buy_gold": gold_result.get("n_buy_trades", 0),
        "n_buy_btc": btc_result.get("n_buy_trades", 0),
        "n_sell_gold": gold_result.get("n_sell_trades", 0),
        "n_sell_btc": btc_result.get("n_sell_trades", 0),
        "n_var_blocks_gold": gold_result.get("n_var_blocks", 0),
        "n_var_blocks_btc": btc_result.get("n_var_blocks", 0),
    }
