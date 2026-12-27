from __future__ import annotations

from typing import Any

import numpy as np


def _ema(x: np.ndarray, period: int) -> np.ndarray:
    out = np.full(len(x), np.nan, dtype=float)
    if len(x) < period:
        return out
    out[period - 1] = np.mean(x[:period])
    alpha = 2.0 / (period + 1.0)
    for i in range(period, len(x)):
        out[i] = alpha * x[i] + (1.0 - alpha) * out[i - 1]
    return out


def _rsi(close: np.ndarray, period: int = 14) -> float | None:
    if len(close) <= period:
        return None
    delta = np.diff(close)
    gain = np.maximum(delta, 0.0)
    loss = np.maximum(-delta, 0.0)
    avg_gain = float(np.mean(gain[:period]))
    avg_loss = float(np.mean(loss[:period]))
    for i in range(period, len(delta)):
        avg_gain = (avg_gain * (period - 1) + gain[i]) / period
        avg_loss = (avg_loss * (period - 1) + loss[i]) / period
    if avg_loss == 0:
        return 100.0 if avg_gain else 50.0
    return float(100.0 - 100.0 / (1.0 + avg_gain / avg_loss))


def _wilder_last(x: np.ndarray, period: int) -> float | None:
    if len(x) < period:
        return None
    value = float(np.mean(x[:period]))
    for item in x[period:]:
        value = (value * (period - 1) + float(item)) / period
    return value


def calculate_indicators(candles: list[dict[str, Any]]) -> dict[str, Any]:
    """Causal indicator snapshot; all outputs use closed candles supplied by caller."""
    if len(candles) < 20:
        return {"status": "insufficient_history", "required": 20, "received": len(candles)}
    o = np.asarray([float(c["open"]) for c in candles])
    h = np.asarray([float(c["high"]) for c in candles])
    l = np.asarray([float(c["low"]) for c in candles])
    c = np.asarray([float(c["close"]) for c in candles])
    v = np.asarray([float(x["volume"]) for x in candles])
    n = len(c)
    ema = {p: _ema(c, p) for p in (9, 20, 21, 50, 100, 200)}
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.r_[c[0], c[:-1]]), np.abs(l - np.r_[c[0], c[:-1]])))
    atr14 = _wilder_last(tr[1:], 14)
    up = np.diff(h)
    down = -np.diff(l)
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr14 = _wilder_last(tr[1:], 14)
    p_dm = _wilder_last(plus_dm, 14)
    m_dm = _wilder_last(minus_dm, 14)
    plus_di = 100.0 * p_dm / tr14 if p_dm is not None and tr14 else None
    minus_di = 100.0 * m_dm / tr14 if m_dm is not None and tr14 else None
    dx = []
    if len(tr) > 14:
        sm_tr = float(np.mean(tr[1:15]))
        sm_p = float(np.mean(plus_dm[:14]))
        sm_m = float(np.mean(minus_dm[:14]))
        for i in range(14, len(plus_dm)):
            sm_tr = (sm_tr * 13 + tr[i + 1]) / 14
            sm_p = (sm_p * 13 + plus_dm[i]) / 14
            sm_m = (sm_m * 13 + minus_dm[i]) / 14
            p = 100 * sm_p / sm_tr if sm_tr else 0
            m = 100 * sm_m / sm_tr if sm_tr else 0
            dx.append(100 * abs(p - m) / (p + m) if p + m else 0)
    adx = _wilder_last(np.asarray(dx), 14) if len(dx) >= 14 else None
    window20 = c[-20:]
    bb_mid = float(np.mean(window20))
    bb_std = float(np.std(window20))
    typical = (h + l + c) / 3.0
    vol_sum = float(np.sum(v[-20:]))
    vwap20 = float(np.sum(typical[-20:] * v[-20:]) / vol_sum) if vol_sum > 0 else None
    vol_mean = float(np.mean(v[-20:]))
    obv = np.cumsum(np.r_[0.0, np.sign(np.diff(c)) * v[1:]])
    donchian_period = min(20, n - 1)
    donchian_high = float(np.max(h[-donchian_period-1:-1]))
    donchian_low = float(np.min(l[-donchian_period-1:-1]))
    keltner_mid = float(ema[20][-1]) if np.isfinite(ema[20][-1]) else None
    ema12 = _ema(c, 12)
    ema26 = _ema(c, 26)
    macd_valid = ema12[25:] - ema26[25:]
    macd_signal_series = _ema(macd_valid, 9)
    macd_line_value = float(macd_valid[-1]) if len(macd_valid) else None
    macd_signal_value = float(macd_signal_series[-1]) if len(macd_signal_series) and np.isfinite(macd_signal_series[-1]) else None
    macd_histogram_value = (macd_line_value - macd_signal_value) if macd_line_value is not None and macd_signal_value is not None else None
    atr = atr14
    close = float(c[-1])
    trend = "range_or_transition"
    if np.isfinite(ema[50][-1]) and np.isfinite(ema[20][-1]):
        if close > ema[20][-1] > ema[50][-1]:
            trend = "bull_trend"
        elif close < ema[20][-1] < ema[50][-1]:
            trend = "bear_trend"
    return {
        "status": "ready",
        "sample_count": n,
        "trend_regime": trend,
        "ema": {str(p): (float(x[-1]) if np.isfinite(x[-1]) else None) for p, x in ema.items()},
        "rsi_14": _rsi(c),
        "adx_14": adx,
        "plus_di_14": plus_di,
        "minus_di_14": minus_di,
        "atr_14": atr,
        "atr_percent": (100.0 * atr / close) if atr is not None and close else None,
        "macd": {
            "line": macd_line_value,
            "signal": macd_signal_value,
            "histogram": macd_histogram_value,
        },
        "bollinger_20": {"middle": bb_mid, "upper": bb_mid + 2 * bb_std, "lower": bb_mid - 2 * bb_std,
                         "bandwidth_percent": 100 * 4 * bb_std / bb_mid if bb_mid else None},
        "donchian_20": {"high": donchian_high, "low": donchian_low,
                        "breakout_up": close > donchian_high, "breakout_down": close < donchian_low},
        "keltner_20": {"middle": keltner_mid, "upper": keltner_mid + 2 * atr if keltner_mid is not None and atr is not None else None,
                       "lower": keltner_mid - 2 * atr if keltner_mid is not None and atr is not None else None},
        "volume": {"sma_20": vol_mean, "relative_20": float(v[-1] / vol_mean) if vol_mean else None,
                   "obv": float(obv[-1]), "vwap_20": vwap20},
        "returns": {"1": float(c[-1] / c[-2] - 1), "3": float(c[-1] / c[-4] - 1) if n >= 4 else None,
                    "12": float(c[-1] / c[-13] - 1) if n >= 13 else None},
        "note": "Indicator snapshot only; not a trade recommendation. Derivatives and true volume profile are not inferred from OHLCV."
    }
