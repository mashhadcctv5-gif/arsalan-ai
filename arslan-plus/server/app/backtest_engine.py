from __future__ import annotations

from typing import Any
import math

import numpy as np


def _ema(x: np.ndarray, period: int) -> np.ndarray:
    out = np.full(len(x), np.nan, dtype=float)
    if len(x) < period:
        return out
    alpha = 2.0 / (period + 1.0)
    value = float(np.mean(x[:period]))
    out[period - 1] = value
    for i in range(period, len(x)):
        value = alpha * float(x[i]) + (1.0 - alpha) * value
        out[i] = value
    return out


def _rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    out = np.full(len(close), np.nan, dtype=float)
    if len(close) <= period:
        return out
    delta = np.diff(close)
    gain = np.maximum(delta, 0.0)
    loss = np.maximum(-delta, 0.0)
    ag = float(np.mean(gain[:period]))
    al = float(np.mean(loss[:period]))
    out[period] = 100.0 if al == 0 and ag > 0 else (50.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al))
    for i in range(period + 1, len(close)):
        ag = (ag * (period - 1) + gain[i - 1]) / period
        al = (al * (period - 1) + loss[i - 1]) / period
        out[i] = 100.0 if al == 0 and ag > 0 else (50.0 if al == 0 else 100.0 - 100.0 / (1.0 + ag / al))
    return out


def _adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    if n <= period * 2:
        return out
    up = high[1:] - high[:-1]
    down = low[:-1] - low[1:]
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = np.maximum(high[1:] - low[1:], np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
    atr = float(np.sum(tr[:period]))
    p = float(np.sum(plus_dm[:period]))
    m = float(np.sum(minus_dm[:period]))
    dx = np.full(n - 1, np.nan, dtype=float)
    for i in range(period, len(tr)):
        if i > period:
            atr = atr - atr / period + tr[i]
            p = p - p / period + plus_dm[i]
            m = m - m / period + minus_dm[i]
        pdi = 100.0 * p / atr if atr else 0.0
        mdi = 100.0 * m / atr if atr else 0.0
        dx[i] = 100.0 * abs(pdi - mdi) / (pdi + mdi) if pdi + mdi else 0.0
    valid = np.flatnonzero(np.isfinite(dx))
    if len(valid) < period:
        return out
    first = int(valid[period - 1])
    adx = float(np.mean(dx[valid[:period]]))
    out[first + 1] = adx
    for i in range(first + 1, len(dx)):
        if np.isfinite(dx[i]):
            adx = ((period - 1) * adx + dx[i]) / period
            out[i + 1] = adx
    return out


def _metrics(name: str, position: np.ndarray, close: np.ndarray,
             fee_bps: float, slippage_bps: float, bars_per_year: int) -> dict[str, Any]:
    market_returns = np.diff(close) / close[:-1]
    held = position[:-1]
    changes = np.diff(np.r_[0.0, position])
    one_way_cost = (fee_bps + slippage_bps) / 10000.0
    costs = np.abs(changes[:-1]) * one_way_cost
    net = held * market_returns - costs
    equity = np.cumprod(1.0 + net)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])
    drawdowns = 1.0 - np.r_[1.0, equity] / peaks
    std = float(np.std(net, ddof=1)) if len(net) > 1 else 0.0
    sharpe = float(np.mean(net) / std * math.sqrt(bars_per_year)) if std > 0 else 0.0
    entries = int(np.sum((position[1:] != 0) & (position[:-1] == 0)) +
                  np.sum((position[1:] * position[:-1]) < 0))
    wins = int(np.sum(net > 0))
    return {
        "strategy": name,
        "total_return_pct": round((float(equity[-1]) - 1.0) * 100.0, 3) if len(equity) else 0.0,
        "max_drawdown_pct": round(float(np.max(drawdowns)) * 100.0, 3) if len(drawdowns) else 0.0,
        "sharpe_annualized": round(sharpe, 3),
        "trades": entries,
        "profitable_bars_pct": round(100.0 * wins / len(net), 2) if len(net) else 0.0,
        "exposure_pct": round(100.0 * float(np.mean(np.abs(held))), 2) if len(held) else 0.0,
        "final_equity_multiple": round(float(equity[-1]), 5) if len(equity) else 1.0,
    }


def compare_strategies(candles: list[dict[str, Any]], timeframe: str,
                       fee_bps: float = 10.0, slippage_bps: float = 5.0) -> dict[str, Any]:
    if len(candles) < 500:
        return {"status": "insufficient_history", "required_candles": 500,
                "received_candles": len(candles), "decision": "WAIT"}
    close = np.asarray([float(x["close"]) for x in candles], dtype=float)
    high = np.asarray([float(x["high"]) for x in candles], dtype=float)
    low = np.asarray([float(x["low"]) for x in candles], dtype=float)
    if not np.all(np.isfinite(close)) or np.any(close <= 0):
        raise ValueError("Backtest requires finite positive close prices")
    n = len(close)
    ema50, ema200 = _ema(close, 50), _ema(close, 200)
    adx = _adx(high, low, close, 14)
    rsi = _rsi(close, 14)
    positions: dict[str, np.ndarray] = {}

    trend = np.zeros(n, dtype=float)
    for i in range(n):
        if np.isfinite(ema50[i]) and np.isfinite(ema200[i]) and np.isfinite(adx[i]) and adx[i] >= 18:
            if close[i] > ema200[i] and ema50[i] > ema200[i]:
                trend[i] = 1.0
            elif close[i] < ema200[i] and ema50[i] < ema200[i]:
                trend[i] = -1.0
    positions["ema50_200_adx18"] = trend

    donchian = np.zeros(n, dtype=float)
    current = 0.0
    for i in range(20, n):
        prior_high = float(np.max(high[i-20:i]))
        prior_low = float(np.min(low[i-20:i]))
        if close[i] > prior_high:
            current = 1.0
        elif close[i] < prior_low:
            current = -1.0
        donchian[i] = current
    positions["donchian20_breakout"] = donchian

    mean_reversion = np.zeros(n, dtype=float)
    current = 0.0
    for i in range(n):
        if np.isfinite(rsi[i]):
            if rsi[i] < 30:
                current = 1.0
            elif rsi[i] > 70:
                current = -1.0
            elif (current > 0 and rsi[i] >= 50) or (current < 0 and rsi[i] <= 50):
                current = 0.0
        mean_reversion[i] = current
    positions["rsi14_mean_reversion"] = mean_reversion

    positions["buy_and_hold"] = np.ones(n, dtype=float)
    interval_minutes = {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440, "1w": 10080}.get(timeframe, 15)
    bars_per_year = int((365.25 * 24 * 60) / interval_minutes)

    # Spot-compatible variants: never open a short position.
    ema_long = np.where((close > ema200) & (ema50 > ema200) & (adx >= 18), 1.0, 0.0)
    ema_long[~(np.isfinite(ema50) & np.isfinite(ema200) & np.isfinite(adx))] = 0.0
    positions["ema50_200_adx18_long_only"] = ema_long

    donchian_long = np.zeros(n, dtype=float)
    current_long = 0.0
    for i in range(20, n):
        if close[i] > float(np.max(high[i-20:i])):
            current_long = 1.0
        elif close[i] < float(np.min(low[i-20:i])):
            current_long = 0.0
        donchian_long[i] = current_long
    positions["donchian20_long_only"] = donchian_long

    rsi_long = np.zeros(n, dtype=float)
    current_long = 0.0
    for i in range(n):
        if np.isfinite(rsi[i]):
            if rsi[i] < 30:
                current_long = 1.0
            elif rsi[i] >= 50:
                current_long = 0.0
        rsi_long[i] = current_long
    positions["rsi14_long_only"] = rsi_long

    # Conservative volatility targeting, capped at 1x exposure and using only past returns.
    vol_target = np.zeros(n, dtype=float)
    bar_returns = np.r_[0.0, np.diff(close) / close[:-1]]
    for i in range(96, n):
        realized = float(np.std(bar_returns[i-96:i], ddof=1)) * math.sqrt(bars_per_year)
        weight = min(1.0, 0.15 / realized) if realized > 0 else 0.0
        vol_target[i] = ema_long[i] * weight
    positions["ema_trend_long_only_vol_target15"] = vol_target

    results = [_metrics(k, v, close, fee_bps, slippage_bps, bars_per_year) for k, v in positions.items()]
    ranked = sorted([x for x in results if x["strategy"] != "buy_and_hold"], key=lambda x: (x["sharpe_annualized"], x["total_return_pct"]), reverse=True)
    return {
        "status": "completed",
        "candle_count": n,
        "timeframe": timeframe,
        "period_start": int(candles[0]["timestamp"]),
        "period_end": int(candles[-1]["timestamp"]),
        "cost_assumptions": {"fee_bps_per_side": fee_bps, "slippage_bps_per_side": slippage_bps,
                             "round_trip_cost_bps": 2.0 * (fee_bps + slippage_bps)},
        "execution_assumption": "Signal is computed at candle close and applied to the next candle return; no leverage; reversals pay two one-way costs.",
        "metrics": results,
        "best_research_candidate": ranked[0]["strategy"] if ranked else None,
        "warning": "Historical simulation only. These fixed rules are not optimized and results do not guarantee future returns. Not a live trading signal.",
    }
