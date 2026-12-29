import time
import os
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import requests
import numpy as np
import pandas as pd

from ml_engine import analyze_with_ml

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

# ==========================================
# ARSALAN AI - CORE ENGINE
# ==========================================

VERSION = "2.1.0"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ARSALAN")

app = FastAPI(
    title="ARSALAN AI",
    description="Multi-timeframe market analysis and decision engine",
    version=VERSION
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# CONFIGURATION
# ==========================================

ASSETS = {
    "BTC": {"binance": "BTCUSDT", "nobitex": "BTCIRT"},
    "DOGE": {"binance": "DOGEUSDT", "nobitex": "DOGEIRT"},
    "ZEC": {"binance": "ZECUSDT", "nobitex": "ZECIRT"},
    "PEPE": {"binance": "PEPEUSDT", "nobitex": "PEPEIRT"},
}

TIMEFRAMES = ["5m", "15m", "1h", "4h", "1d", "1w"]
HIGHER_TIMEFRAMES = {
    "5m": ["15m", "1h"],
    "15m": ["1h", "4h"],
    "1h": ["4h", "1d"],
    "4h": ["1d", "1w"],
    "1d": ["1w"],
    "1w": [],
}

BINANCE_URL = "https://api.binance.com"
NOBITEX_URL = "https://apiv2.nobitex.ir"
NOBITEX_PROXY_URL = os.getenv("NOBITEX_PROXY_URL", "").strip()
TIMEOUT = 12
KLINE_LIMIT = 250

session = requests.Session()
session.headers.update({"User-Agent": f"ARSALAN-AI/{VERSION}"})

state_lock = threading.Lock()
system_state = {
    "last_provider": None,
    "last_success": None,
    "binance_available": None,
    "nobitex_available": None,
    "last_error": None,
}


# ==========================================
# SYSTEM UTILITIES
# ==========================================

def update_state(provider):
    with state_lock:
        system_state["last_provider"] = provider
        system_state["last_success"] = int(time.time())
        system_state["last_error"] = None
        if provider == "Binance":
            system_state["binance_available"] = True
        elif provider == "Nobitex":
            system_state["nobitex_available"] = True


def validate_price(price):
    price = float(price)
    if not np.isfinite(price) or price <= 0:
        raise ValueError("Invalid market price")
    return price


# ==========================================
# BINANCE MARKET DATA
# ==========================================

def get_binance_price(symbol):
    response = session.get(
        f"{BINANCE_URL}/api/v3/ticker/price",
        params={"symbol": symbol},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    return validate_price(response.json()["price"])


def get_binance_klines(symbol, interval, limit=KLINE_LIMIT):
    response = session.get(
        f"{BINANCE_URL}/api/v3/klines",
        params={"symbol": symbol, "interval": interval, "limit": limit},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()

    if not isinstance(data, list) or len(data) < 50:
        raise ValueError("Insufficient historical market data")

    columns = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore",
    ]
    frame = pd.DataFrame(data, columns=columns)

    for column in ["open", "high", "low", "close", "volume"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame["close_time"] = pd.to_numeric(frame["close_time"], errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close", "volume", "close_time"])

    # Exclude the currently-forming candle so signals use closed candles only.
    now_ms = int(time.time() * 1000)
    frame = frame.loc[frame["close_time"] < now_ms].reset_index(drop=True)

    if len(frame) < 50:
        raise ValueError("Insufficient closed candles after data validation")

    if (frame[["open", "high", "low", "close", "volume"]] <= 0).any().any():
        raise ValueError("Invalid non-positive candle values")

    return frame


# ==========================================
# NOBITEX BACKUP - LIVE PRICE ONLY
# ==========================================

def nobitex_get(url, **kwargs):
    # Nobitex public API requires Iranian egress IPs. An optional Iran-based
    # HTTP(S) proxy can be configured through Railway variable NOBITEX_PROXY_URL.
    proxies = {"http": NOBITEX_PROXY_URL, "https": NOBITEX_PROXY_URL} if NOBITEX_PROXY_URL else None
    return session.get(url, proxies=proxies, **kwargs)


def get_nobitex_price(symbol):
    response = nobitex_get(f"{NOBITEX_URL}/v3/orderbook/{symbol}", timeout=TIMEOUT)
    response.raise_for_status()
    data = response.json()
    bids, asks = data.get("bids", []), data.get("asks", [])
    if not bids or not asks:
        raise ValueError("Nobitex orderbook unavailable")
    bid, ask = validate_price(bids[0][0]), validate_price(asks[0][0])
    if ask < bid:
        raise ValueError("Invalid Nobitex orderbook")
    return (bid + ask) / 2


def get_nobitex_usdt_rate():
    return get_nobitex_price("USDTIRT")


NOBITEX_RESOLUTION = {"5m": "5", "15m": "15", "1h": "60", "4h": "240", "1d": "D", "1w": "D"}
TIMEFRAME_SECONDS = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400, "1w": 604800}


def _fetch_nobitex_ohlc(symbol, timeframe, limit=KLINE_LIMIT):
    seconds = TIMEFRAME_SECONDS[timeframe]
    weekly = timeframe == "1w"
    step = 86400 if weekly else seconds
    end = int(time.time())
    start = end - step * min(limit * (7 if weekly else 1) + 10, 5000)
    response = nobitex_get(
        f"{NOBITEX_URL}/market/udf/history",
        params={"symbol": symbol, "resolution": NOBITEX_RESOLUTION[timeframe], "from": start, "to": end},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    raw = response.json()
    if raw.get("s") != "ok" or not raw.get("t"):
        raise ValueError("Nobitex OHLC unavailable for " + symbol)

    frame = pd.DataFrame({
        "open_time": pd.to_numeric(raw["t"], errors="coerce") * 1000,
        "open": pd.to_numeric(raw["o"], errors="coerce"),
        "high": pd.to_numeric(raw["h"], errors="coerce"),
        "low": pd.to_numeric(raw["l"], errors="coerce"),
        "close": pd.to_numeric(raw["c"], errors="coerce"),
        "volume": pd.to_numeric(raw.get("v", [0] * len(raw["t"])), errors="coerce"),
    }).dropna()

    if weekly:
        frame["date"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
        frame = frame.set_index("date").resample("W-MON", label="left", closed="left").agg({
            "open_time": "first", "open": "first", "high": "max", "low": "min",
            "close": "last", "volume": "sum",
        }).dropna().reset_index(drop=True)

    frame["close_time"] = frame["open_time"] + seconds * 1000 - 1
    frame = frame.loc[frame["close_time"] < int(time.time() * 1000)].tail(limit).reset_index(drop=True)
    if len(frame) < 50 or (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Insufficient or invalid Nobitex closed candles for " + symbol)
    return frame


def get_nobitex_klines(symbol, timeframe, limit=KLINE_LIMIT):
    # Normalize each historical asset candle with the matching historical
    # USDTIRT close. Using today's FX rate for every past candle distorts
    # historical returns and can change the model's prediction materially.
    asset_frame = _fetch_nobitex_ohlc(symbol, timeframe, limit)
    fx_frame = _fetch_nobitex_ohlc("USDTIRT", timeframe, limit)
    fx_frame = fx_frame[["open_time", "close"]].rename(columns={"close": "usdt_irt_close"})
    frame = asset_frame.merge(fx_frame, on="open_time", how="inner", validate="one_to_one")

    if len(frame) < 50:
        raise ValueError("Insufficient overlapping Nobitex asset/USDTIRT candles")

    fx = frame["usdt_irt_close"].astype(float)
    if (fx <= 0).any() or not np.isfinite(fx).all():
        raise ValueError("Invalid historical USDTIRT conversion candles")

    # Use the same timestamp's FX close for all four OHLC values. This keeps
    # each candle internally consistent without introducing today's FX rate
    # into the entire historical series.
    for column in ("open", "high", "low", "close"):
        frame[column] = frame[column].astype(float) / fx

    frame = frame.drop(columns=["usdt_irt_close"])
    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Invalid normalized Nobitex OHLC values")

    with state_lock:
        system_state["nobitex_available"] = True
    return frame.tail(limit).reset_index(drop=True)


def get_market_candles(asset, timeframe, limit=KLINE_LIMIT, provider_mode="binance"):
    mode = provider_mode if provider_mode in ("binance", "nobitex", "combined") else "binance"
    frames, errors = [], []
    if mode in ("binance", "combined"):
        try:
            frames.append(("Binance", get_binance_klines(ASSETS[asset]["binance"], timeframe, limit)))
            with state_lock:
                system_state["binance_available"] = True
        except Exception as error:
            with state_lock:
                system_state["binance_available"] = False
            errors.append("Binance: " + str(error))
            if mode == "binance":
                raise
    if mode in ("nobitex", "combined"):
        try:
            frames.append(("Nobitex", get_nobitex_klines(ASSETS[asset]["nobitex"], timeframe, limit)))
        except Exception as error:
            with state_lock:
                system_state["nobitex_available"] = False
            errors.append("Nobitex: " + str(error))
            if mode == "nobitex":
                raise
    if not frames:
        raise ValueError("No selected provider is available: " + "; ".join(errors))
    if len(frames) == 1:
        return frames[0][1], frames[0][0], errors
    a, b = frames[0][1], frames[1][1]
    joined = a.merge(b, on="open_time", suffixes=("_bn", "_no"))
    if len(joined) < 50:
        raise ValueError("Not enough overlapping candles for combined providers")
    out = pd.DataFrame({"open_time": joined["open_time"]})
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = (joined[col + "_bn"] + joined[col + "_no"]) / 2
    out["close_time"] = out["open_time"] + TIMEFRAME_SECONDS[timeframe] * 1000 - 1
    return out.tail(limit).reset_index(drop=True), "Binance+Nobitex (average)", errors


def get_market_data(asset, provider_mode="binance"):
    mode = provider_mode if provider_mode in ("binance", "nobitex", "combined") else "binance"
    values, errors = [], []
    if mode in ("binance", "combined"):
        try:
            values.append(("Binance", get_binance_price(ASSETS[asset]["binance"])))
            with state_lock:
                system_state["binance_available"] = True
        except Exception as error:
            with state_lock:
                system_state["binance_available"] = False
            errors.append("Binance: " + str(error))
            if mode == "binance":
                raise HTTPException(status_code=503, detail="Binance unavailable")
    if mode in ("nobitex", "combined"):
        try:
            values.append(("Nobitex", get_nobitex_price(ASSETS[asset]["nobitex"]) / get_nobitex_usdt_rate()))
            with state_lock:
                system_state["nobitex_available"] = True
        except Exception as error:
            with state_lock:
                system_state["nobitex_available"] = False
            errors.append("Nobitex: " + str(error))
            if mode == "nobitex":
                raise HTTPException(status_code=503, detail="Nobitex unavailable")
    if not values:
        raise HTTPException(status_code=503, detail="No selected provider is available")
    price = sum(v for _, v in values) / len(values)
    names = [name for name, _ in values]
    provider = names[0] if len(names) == 1 else "Binance+Nobitex (average)"
    return {
        "asset": asset, "price": price, "currency": "USDT", "provider": provider,
        "providers_used": names, "provider_errors": errors,
        "timestamp": int(time.time()),
    }


# ==========================================
# TECHNICAL INDICATORS
# ==========================================

def calculate_indicators(frame):
    close = frame["close"]
    high = frame["high"]
    low = frame["low"]

    ema_9 = close.ewm(span=9, adjust=False).mean()
    ema_21 = close.ewm(span=21, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()
    ema_200 = close.ewm(span=200, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = (100 - (100 / (1 + rs))).fillna(50.0)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0.0)

    macd_fast = close.ewm(span=12, adjust=False).mean()
    macd_slow = close.ewm(span=26, adjust=False).mean()
    macd = macd_fast - macd_slow
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    histogram = macd - macd_signal

    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.ewm(alpha=1 / 14, adjust=False).mean()

    values = {
        "price": close.iloc[-1],
        "ema_9": ema_9.iloc[-1],
        "ema_21": ema_21.iloc[-1],
        "ema_50": ema_50.iloc[-1],
        "ema_200": ema_200.iloc[-1],
        "rsi": rsi.iloc[-1],
        "macd": macd.iloc[-1],
        "macd_signal": macd_signal.iloc[-1],
        "macd_histogram": histogram.iloc[-1],
        "atr": atr.iloc[-1],
    }

    for key, value in values.items():
        values[key] = float(value)
        if not np.isfinite(values[key]):
            raise ValueError(f"Invalid indicator: {key}")

    if values["atr"] <= 0:
        raise ValueError("Invalid ATR value")

    return values


# ==========================================
# SIGNAL AND RISK ENGINE
# ==========================================

def generate_signal(indicators):
    score = 0
    price = indicators["price"]
    rsi = indicators["rsi"]

    score += 1 if indicators["ema_9"] > indicators["ema_21"] else -1
    score += 1 if indicators["ema_21"] > indicators["ema_50"] else -1
    score += 1 if price > indicators["ema_200"] else -1

    if 50 <= rsi < 70:
        score += 1
    elif 30 < rsi < 50 or rsi >= 70:
        score -= 1
    elif rsi <= 30:
        score += 1

    score += 1 if indicators["macd"] > indicators["macd_signal"] else -1

    signal = "LONG" if score >= 3 else "SHORT" if score <= -3 else "WAIT"
    return {
        "signal": signal,
        "score": score,
        # This is a rule-score strength, not a statistical win probability.
        "confidence": min(95, int(50 + abs(score) * 9)),
        "confidence_type": "rule_score_strength_not_win_probability",
    }


def combine_timeframe_signals(base_signal, higher_signals):
    if not higher_signals:
        return {
            **base_signal,
            "method": "single_timeframe",
            "higher_timeframe_agreement": None,
        }

    higher_scores = [item["decision"]["score"] for item in higher_signals]
    average_higher = sum(higher_scores) / len(higher_scores)
    combined_score = base_signal["score"] + (0.75 * average_higher)

    if combined_score >= 3.5:
        signal = "LONG"
    elif combined_score <= -3.5:
        signal = "SHORT"
    else:
        signal = "WAIT"

    matching = sum(
        1 for item in higher_signals
        if item["decision"]["signal"] == signal and signal != "WAIT"
    )
    agreement = round(matching / len(higher_signals), 2) if signal != "WAIT" else 0.0

    return {
        "signal": signal,
        "score": round(combined_score, 2),
        "confidence": min(95, int(50 + min(abs(combined_score), 5) * 9)),
        "confidence_type": "rule_score_strength_not_win_probability",
        "method": "multi_timeframe_consensus",
        "higher_timeframe_agreement": agreement,
        "higher_timeframe_count": len(higher_signals),
    }


def calculate_risk(indicators, signal):
    price = indicators["price"]
    atr = indicators["atr"]

    if signal == "LONG":
        stop_loss = price - (atr * 1.5)
        targets = [price + atr * multiple for multiple in (2, 3, 4, 5)]
    elif signal == "SHORT":
        stop_loss = price + (atr * 1.5)
        targets = [price - atr * multiple for multiple in (2, 3, 4, 5)]
    else:
        return {"entry": None, "stop_loss": None, "targets": []}

    return {
        "entry": price,
        "stop_loss": stop_loss,
        "targets": targets,
        "risk_unit_atr": 1.5,
    }


# ==========================================
# MULTI-TIMEFRAME ANALYSIS
# ==========================================

def analyze_market(asset, timeframe, include_ml=True, provider_mode="binance"):
    try:
        # Fetch one canonical closed-candle snapshot for both technical and ML
        # analysis so a provider fallback or a candle rollover cannot split inputs.
        base_frame, selected_provider, provider_errors = get_market_candles(
            asset, timeframe, limit=1000, provider_mode=provider_mode
        )
        indicators = calculate_indicators(base_frame)
        base_decision = generate_signal(indicators)

        timeframe_context = []
        for higher_timeframe in HIGHER_TIMEFRAMES[timeframe]:
            higher_frame, _, _ = get_market_candles(asset, higher_timeframe, provider_mode=provider_mode)
            higher_indicators = calculate_indicators(higher_frame)
            higher_decision = generate_signal(higher_indicators)
            timeframe_context.append({
                "timeframe": higher_timeframe,
                "decision": higher_decision,
                "price": higher_indicators["price"],
            })

        decision = combine_timeframe_signals(base_decision, timeframe_context)

        # Dashboard cards and chart analysis must use the same technical + ML decision path.
        if include_ml:
            ml_result = analyze_with_ml(asset, timeframe, base_frame, provider=selected_provider)
        else:
            ml_result = {"status": "deferred_for_dashboard", "signal": "WAIT"}

        technical_signal = decision["signal"]
        if ml_result.get("status") == "trained":
            ml_signal = ml_result["signal"]
            if technical_signal in ("LONG", "SHORT") and technical_signal == ml_signal:
                decision["decision_basis"] = "technical_and_ml_agreement"
            else:
                decision["signal"] = "WAIT"
                decision["decision_basis"] = "technical_ml_disagreement_or_no_direction"
            decision["technical_signal"] = technical_signal
            decision["ml_signal"] = ml_signal
        else:
            decision["decision_basis"] = "technical_fallback_ml_unavailable"
            decision["technical_signal"] = technical_signal
            decision["ml_status"] = ml_result.get("status")

        candidate_signal = decision["signal"]
        if candidate_signal not in ("LONG", "SHORT"):
            candidate_signal = decision.get("technical_signal", base_decision["signal"])
        # Keep four preview target levels visible even while the final decision is WAIT.
        if candidate_signal not in ("LONG", "SHORT"):
            candidate_signal = "LONG" if float(decision.get("score") or base_decision["score"]) >= 0 else "SHORT"
        risk = calculate_risk(indicators, candidate_signal)
        ml_agreement = float(ml_result.get("model_agreement") or 0)
        targets_confirmed = (
            decision.get("signal") in ("LONG", "SHORT")
            and float(decision.get("confidence") or 0) >= 75
            and float(decision.get("higher_timeframe_agreement") or 0) >= 0.5
            and decision.get("decision_basis") == "technical_and_ml_agreement"
            and ml_result.get("status") == "trained"
            and ml_agreement >= 0.67
        )
        risk["status"] = "confirmed" if targets_confirmed else ("preview" if risk["targets"] else "unavailable")
        risk["direction"] = candidate_signal if risk["targets"] else None
        risk["target_multiples_atr"] = [2, 3, 4, 5]
        risk["display_mode"] = "horizontal_lines" if targets_confirmed else "colored_points"

        with state_lock:
            system_state["last_provider"] = selected_provider
            system_state["last_success"] = int(time.time())
            system_state["last_error"] = "; ".join(provider_errors) if provider_errors else None

        return {
            "system": "ARSALAN AI",
            "version": VERSION,
            "asset": asset,
            "timeframe": timeframe,
            "provider": selected_provider,
            "provider_errors": provider_errors,
            "timestamp": int(time.time()),
            "market": {"price": indicators["price"], "currency": "USDT"},
            "candles": [
                {
                    "time": int(float(row["open_time"]) / 1000),
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "volume": float(row["volume"]),
                }
                for _, row in base_frame.tail(250).iterrows()
            ],
            "indicators": {
                "RSI": indicators["rsi"],
                "EMA_9": indicators["ema_9"],
                "EMA_21": indicators["ema_21"],
                "EMA_50": indicators["ema_50"],
                "EMA_200": indicators["ema_200"],
                "MACD": indicators["macd"],
                "MACD_signal": indicators["macd_signal"],
                "MACD_histogram": indicators["macd_histogram"],
                "ATR": indicators["atr"],
            },
            "decision": decision,
            "ml_analysis": ml_result,
            "base_timeframe_decision": base_decision,
            "higher_timeframes": timeframe_context,
            "risk_management": risk,
            "data_quality": {
                "status": "valid",
                "closed_candles_only": True,
                "base_candles": len(base_frame),
                "higher_timeframes_checked": len(timeframe_context),
            },
            "data_status": "valid",
            "provider_note": "Candles and prices use the selected provider mode; combined mode averages overlapping Binance and Nobitex data in USDT.",
            "ml_note": "Three classifiers use a chronological holdout; vote agreement is not a win probability.",
        }

    except Exception as error:
        logger.exception("Analysis failed for %s %s", asset, timeframe)
        with state_lock:
            system_state["last_error"] = str(error)
        raise HTTPException(
            status_code=503,
            detail="Technical analysis unavailable for the selected provider mode. Valid closed candles are required.",
        )


# ==========================================
# API ROUTES
# ==========================================



def run_historical_backtest(frame, horizon=3, fee_bps=10, slippage_bps=5):
    """
    Non-overlapping, close-to-close historical test of the existing technical
    rule engine. Signals use information available at candle close; outcomes
    are measured only on later closed candles.
    """
    if len(frame) < 250:
        raise ValueError("At least 250 closed candles are required")

    data = frame.reset_index(drop=True).copy()
    close = data["close"].astype(float)
    high = data["high"].astype(float)
    low = data["low"].astype(float)

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = (100 - (100 / (1 + rs))).fillna(50.0)
    rsi = rsi.mask((loss == 0) & (gain > 0), 100.0)
    rsi = rsi.mask((gain == 0) & (loss > 0), 0.0)

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_signal = macd.ewm(span=9, adjust=False).mean()

    score = pd.Series(0, index=data.index, dtype="int64")
    score += np.where(ema9 > ema21, 1, -1)
    score += np.where(ema21 > ema50, 1, -1)
    score += np.where(close > ema200, 1, -1)
    score += np.where((rsi >= 50) & (rsi < 70), 1,
                      np.where(((rsi > 30) & (rsi < 50)) | (rsi >= 70), -1,
                               np.where(rsi <= 30, 1, 0)))
    score += np.where(macd > macd_signal, 1, -1)

    signals = np.where(score >= 3, 1, np.where(score <= -3, -1, 0))
    round_trip_cost = 2 * (fee_bps + slippage_bps) / 10000.0
    trades = []
    next_entry_index = 0

    # Leave the final horizon candles out because their outcomes are unknown.
    for index in range(200, len(data) - horizon):
        direction = int(signals[index])
        if direction == 0 or index < next_entry_index:
            continue

        entry = float(close.iloc[index])
        exit_price = float(close.iloc[index + horizon])
        if entry <= 0 or exit_price <= 0:
            continue

        gross_return = (exit_price / entry - 1.0) * direction
        net_return = gross_return - round_trip_cost
        trades.append({
            "entry_time": int(float(data.iloc[index]["open_time"]) / 1000),
            "exit_time": int(float(data.iloc[index + horizon]["close_time"]) / 1000),
            "side": "LONG" if direction > 0 else "SHORT",
            "entry": entry,
            "exit": exit_price,
            "gross_return_pct": round(gross_return * 100, 4),
            "net_return_pct": round(net_return * 100, 4),
            "result": "WIN" if net_return > 0 else "LOSS",
        })
        # One position at a time: do not count overlapping forward outcomes.
        next_entry_index = index + horizon

    if not trades:
        return {
            "status": "insufficient_trades",
            "reason": "No eligible non-overlapping LONG/SHORT trades in this sample.",
            "candles_tested": len(data) - 200 - horizon,
            "trades": 0,
        }

    returns = np.array([item["net_return_pct"] / 100 for item in trades], dtype=float)
    wins = returns[returns > 0]
    losses = returns[returns <= 0]
    gross_profit = float(wins.sum())
    gross_loss = float(abs(losses.sum()))
    equity = np.cumprod(1 + returns)
    running_peak = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
    drawdowns = equity / running_peak - 1

    first_time = int(float(data.iloc[200]["open_time"]) / 1000)
    last_time = int(float(data.iloc[-horizon - 1]["close_time"]) / 1000)
    return {
        "status": "complete",
        "method": "historical_non_overlapping_fixed_horizon_rule_backtest",
        "strategy": "existing technical score: LONG >= 3, SHORT <= -3",
        "outcome_horizon_candles": horizon,
        "candles_received": len(data),
        "candles_tested": len(data) - 200 - horizon,
        "period": {"start": first_time, "end": last_time},
        "cost_assumptions": {
            "fee_bps_per_side": fee_bps,
            "slippage_bps_per_side": slippage_bps,
            "round_trip_cost_pct": round(round_trip_cost * 100, 4),
        },
        "trades": len(trades),
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "win_rate_pct": round(float(len(wins) / len(trades) * 100), 2),
        "average_net_return_pct": round(float(returns.mean() * 100), 4),
        "total_compounded_return_pct": round(float((equity[-1] - 1) * 100), 4),
        "profit_factor": round(gross_profit / gross_loss, 4) if gross_loss > 0 else None,
        "max_drawdown_pct": round(float(drawdowns.min() * 100), 4),
        "trade_log": trades[-100:],
        "limitations": [
            "This tests the technical rule engine only; it is not an ML walk-forward backtest.",
            "Signals are evaluated at candle close and outcomes at the close after the configured horizon.",
            "Fee and slippage are explicit assumptions; actual fills may differ.",
            "Historical results do not guarantee future performance.",
        ],
    }


@app.get("/v1/backtest/{asset}")
def historical_backtest(
    asset: str,
    timeframe: str = Query(default="1h"),
    limit: int = Query(default=1000, ge=250, le=1000),
    horizon: int = Query(default=3, ge=1, le=20),
    fee_bps: float = Query(default=5, ge=0, le=100),
    slippage_bps: float = Query(default=5, ge=0, le=100),
    provider_mode: str = Query(default="binance", alias="providers"),
):
    asset = asset.upper()
    if asset not in ASSETS:
        raise HTTPException(status_code=404, detail="Unsupported asset")
    if timeframe not in TIMEFRAMES:
        raise HTTPException(status_code=400, detail="Unsupported timeframe")
    try:
        frame, selected_provider, _ = get_market_candles(asset, timeframe, limit=limit, provider_mode=provider_mode)
        report = run_historical_backtest(
            frame, horizon=horizon, fee_bps=fee_bps, slippage_bps=slippage_bps
        )
        return {
            "system": "ARSALAN AI",
            "asset": asset,
            "timeframe": timeframe,
            "provider": selected_provider,
            "backtest": report,
            "timestamp": int(time.time()),
        }
    except HTTPException:
        raise
    except Exception as error:
        logger.exception("Backtest failed for %s %s", asset, timeframe)
        raise HTTPException(status_code=503, detail="Historical backtest unavailable")


@app.get("/v1/klines/{asset}")
def klines(asset: str, timeframe: str = Query(default="1h"), limit: int = Query(default=250, ge=50, le=1000), provider_mode: str = Query(default="binance", alias="providers")):
    asset = asset.upper()
    if asset not in ASSETS:
        raise HTTPException(status_code=404, detail="Unsupported asset")
    if timeframe not in TIMEFRAMES:
        raise HTTPException(status_code=400, detail="Unsupported timeframe")
    try:
        frame, selected_provider, provider_errors = get_market_candles(asset, timeframe, limit=limit, provider_mode=provider_mode)
        candles = []
        for _, row in frame.iterrows():
            candles.append({
                "time": int(float(row["open_time"]) / 1000),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
            })
        return {
            "system": "ARSALAN AI",
            "asset": asset,
            "timeframe": timeframe,
            "provider": selected_provider,
            "provider_errors": provider_errors,
            "candles": candles,
            "count": len(candles),
            "closed_candles_only": True,
        }
    except Exception as error:
        logger.exception("Candle data unavailable for %s %s", asset, timeframe)
        raise HTTPException(status_code=503, detail="Closed candles unavailable for the selected provider mode")



@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    return """
<!doctype html><html lang="fa" dir="rtl"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ARSALAN AI | داشبورد</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#09111f;color:#e5edf8;font-family:Tahoma,Arial,sans-serif}
main{max-width:1180px;margin:auto;padding:18px}header{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
h1{font-size:23px;margin:4px 0}.muted{color:#91a2ba;font-size:12px}
select,button{background:#172338;color:#e5edf8;border:1px solid #30425d;border-radius:9px;padding:10px}
button{cursor:pointer}.toolbar{display:flex;gap:8px;flex-wrap:wrap}
.provider-switch{display:inline-flex;align-items:center;gap:6px;padding:6px 9px;border:1px solid #30425d;border-radius:9px;background:#111d30;font-size:12px}
.provider-switch input{accent-color:#36d399;width:15px;height:15px}.provider-lamp{width:9px;height:9px;border-radius:50%;display:inline-block;background:#64748b;box-shadow:0 0 0 2px #263852}
.provider-lamp.on{background:#36d399;box-shadow:0 0 9px #36d399}.provider-lamp.off{background:#fb7185;box-shadow:0 0 8px #fb7185}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;margin-top:16px}
.card{background:#111d30;border:1px solid #263852;border-radius:13px;padding:14px}
.signal{font-size:22px;font-weight:bold;margin:8px 0}.LONG{color:#36d399}.SHORT{color:#fb7185}.WAIT{color:#fbbf24}
.meta{display:flex;justify-content:space-between;gap:8px;margin-top:8px;color:#a8b7cc;font-size:12px}
.cardbutton{cursor:pointer;text-align:right}.cardbutton.active{border-color:#60a5fa;box-shadow:0 0 0 1px #60a5fa}
.chartbox{margin-top:16px}.charthead{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;align-items:center}
canvas{width:100%;height:380px;display:block;margin-top:12px;background:#0b1628;border-radius:10px;touch-action:none;cursor:grab}
.chartbox:fullscreen{width:100vw;height:100dvh;margin:0;border:0;border-radius:0;padding:16px;display:flex;flex-direction:column;background:#09111f;overflow:auto}
.chartbox.chart-fullscreen-fallback{position:fixed;inset:0;z-index:9999;width:100vw;height:100dvh;margin:0;border:0;border-radius:0;padding:16px;display:flex;flex-direction:column;background:#09111f;overflow:auto}
.chartbox:fullscreen canvas{height:auto;min-height:0;flex:1;margin-top:12px}
.chartbox.chart-fullscreen-fallback canvas{height:auto;min-height:0;flex:1;margin-top:12px}
.chartbox:fullscreen #chartNote{padding-top:8px}
@media(max-width:600px){.chartbox:fullscreen{padding:10px}.chartbox:fullscreen .charthead{gap:8px}}
table{width:100%;border-collapse:collapse;margin-top:10px}td,th{padding:11px;border-bottom:1px solid #263852;text-align:right;font-size:12px}
.badge{border-radius:20px;padding:5px 9px;background:#1d2b42}.empty{padding:18px;text-align:center;color:#91a2ba}
.strong{color:#36d399}.weak{color:#fbbf24}
@media(max-width:600px){main{padding:12px}canvas{height:300px}}
</style></head><body><main>
<header><div><h1>ARSALAN AI</h1><div class="muted">سامانه تحلیل چندبازه‌ای و پایش سیگنال‌ها</div></div>
<div class="toolbar"><label class="provider-switch"><input id="binanceToggle" type="checkbox" checked><span id="binanceLamp" class="provider-lamp"></span>بایننس</label><label class="provider-switch"><input id="nobitexToggle" type="checkbox"><span id="nobitexLamp" class="provider-lamp"></span>نوبیتکس</label><select id="tf"><option>5m</option><option>15m</option><option selected>1h</option><option>4h</option><option>1d</option><option>1w</option></select><button onclick="refreshAll()">به‌روزرسانی</button></div></header>
<section class="grid" id="cards"><div class="card empty">در حال دریافت سیگنال‌ها...</div></section>
<section class="card chartbox"><div class="charthead"><div><b id="chartTitle">نمودار BTC</b><div class="muted" id="chartSub">کندل‌های بسته‌شده Binance</div></div><div class="toolbar"><select id="asset"><option>BTC</option><option>DOGE</option><option>ZEC</option><option>PEPE</option></select><button id="zoomIn" type="button" aria-label="بزرگ‌نمایی">＋</button><button id="zoomOut" type="button" aria-label="کوچک‌نمایی">－</button><button id="zoomReset" type="button">نمای کامل</button><button id="fullscreenToggle" type="button">تمام‌صفحه</button><span class="badge" id="markerState">در حال بررسی قدرت سیگنال</span></div></div>
<canvas id="priceChart" width="1100" height="380"></canvas><div class="muted" id="chartNote">علامت روی نمودار فقط برای سیگنال قوی و هم‌جهت با مدل هوش مصنوعی نمایش داده می‌شود.</div></section>
<section class="card" style="margin-top:14px"><h3>فهرست همه سیگنال‌ها</h3><div class="muted">سیگنال‌های ضعیف و WAIT در این فهرست باقی می‌مانند و روی نمودار علامت نمی‌خورند.</div><div id="rows" class="empty">در انتظار داده</div></section>
<div class="muted" style="margin-top:14px" id="updated"></div></main>
<script>
const $=id=>document.getElementById(id);
let providerMode='binance';
function selectedProviderMode(){const b=$('binanceToggle').checked,n=$('nobitexToggle').checked;if(b&&n)return 'combined';if(n)return 'nobitex';return 'binance'}
function providerQuery(){return '&providers='+encodeURIComponent(providerMode)}
function syncProviderMode(){if(!$('binanceToggle').checked&&!$('nobitexToggle').checked){$('binanceToggle').checked=true}providerMode=selectedProviderMode();localStorage.setItem('arslanProviderMode',providerMode);refreshAll()}
async function refreshProviderHealth(){try{const r=await fetch('/v1/providers/health');if(!r.ok)throw Error('health');const h=await r.json();$('binanceLamp').className='provider-lamp '+(h.binance?.available?'on':'off');$('nobitexLamp').className='provider-lamp '+(h.nobitex?.available?'on':'off');$('binanceLamp').title=h.binance?.available?'متصل':'قطع یا ناقص';$('nobitexLamp').title=h.nobitex?.available?'متصل':(h.nobitex?.iran_proxy_configured?'خطای اتصال نوبیتکس':'برای نوبیتکس IP ایران لازم است')}catch(e){$('binanceLamp').className='provider-lamp off';$('nobitexLamp').className='provider-lamp off'}}
let candleData=[];let btcLineData=[];let viewRequestId=0;let chartWindow=100,chartOffset=0,lastMarker=null,lastRisk=null,dragStart=null;const activePointers=new Map();let pinchState=null;
function fmt(v){const n=Number(v);if(!Number.isFinite(n))return '—';if(n===0)return '0';const decimals=Math.max(0,Math.min(20,11-Math.floor(Math.log10(Math.abs(n)))));return n.toFixed(decimals).replace(/(\.\d*?[1-9])0+$|\.0+$/,'$1')}
function drawChart(marker,risk){
 if(arguments.length>0){lastMarker=marker;lastRisk=risk}
 marker=lastMarker;risk=lastRisk;
 const c=$('priceChart'),ctx=c.getContext('2d'),dpr=window.devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;
 c.width=Math.floor(w*dpr);c.height=Math.floor(h*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
 if(!candleData.length){ctx.fillStyle='#91a2ba';ctx.fillText('داده نمودار در دسترس نیست',20,30);return}
 const end=Math.max(1,candleData.length-chartOffset),start=Math.max(0,end-chartWindow);
 const data=candleData.slice(start,end),pad={l:12,r:174,t:22,b:24};
 const targets=(risk&&Array.isArray(risk.targets)?risk.targets:[]).filter(v=>v!==null&&v!==undefined).map(Number).filter(Number.isFinite);
 const stopValue=risk&&risk.stop_loss;
 const stop=stopValue===null||stopValue===undefined?NaN:Number(stopValue);
 const levels=[...targets,...(Number.isFinite(stop)?[stop]:[])];
 const candleLows=data.map(x=>Number(x.low)).filter(Number.isFinite),candleHighs=data.map(x=>Number(x.high)).filter(Number.isFinite);
 const lo=Math.min(...candleLows,...levels),hi=Math.max(...candleHighs,...levels),range=(hi-lo)||1;
 const plotHeight=h-pad.t-pad.b;
 const y=v=>pad.t+((hi-Number(v))/range)*plotHeight,step=(w-pad.l-pad.r)/data.length,bw=Math.max(2,step*.62);
 ctx.strokeStyle='#23344d';ctx.lineWidth=1;ctx.fillStyle='#8da1bb';ctx.font='11px Arial';
 for(let i=0;i<5;i++){let yy=pad.t+i*(h-pad.t-pad.b)/4;ctx.beginPath();ctx.moveTo(pad.l,yy);ctx.lineTo(w-pad.r,yy);ctx.stroke();let val=hi-i*range/4;ctx.fillText(fmt(val),w-pad.r+8,yy+4)}
 data.forEach((v,i)=>{const x=pad.l+i*step+step/2,up=v.close>=v.open,col=up?'#28c995':'#f16b82';ctx.strokeStyle=col;ctx.fillStyle=col;ctx.beginPath();ctx.moveTo(x,y(v.high));ctx.lineTo(x,y(v.low));ctx.stroke();let top=y(Math.max(v.open,v.close)),bottom=y(Math.min(v.open,v.close));ctx.fillRect(x-bw/2,top,bw,Math.max(1,bottom-top))});
 // BTC is shown as a muted, normalized trend overlay so its different price scale
 // does not distort the selected asset's candles. Match candles by timestamp.
 if($('asset').value!=='BTC' && btcLineData.length>1){
   const btcByTime=new Map(btcLineData.map(v=>[v.time,v.close]));
   const matched=data.map(v=>({time:v.time,close:btcByTime.get(v.time)})).filter(v=>Number.isFinite(v.close));
   if(matched.length>1){
     const bmin=Math.min(...matched.map(v=>v.close)),bmax=Math.max(...matched.map(v=>v.close));
     const span=(bmax-bmin)||1;
     ctx.save();ctx.globalAlpha=0.48;ctx.strokeStyle='#9aa9bd';ctx.lineWidth=1.8;ctx.setLineDash([4,4]);ctx.beginPath();
     matched.forEach((v,i)=>{const candleIndex=data.findIndex(x=>x.time===v.time);const x=pad.l+(candleIndex+.5)*step;const normalized=0.25+0.5*((v.close-bmin)/span);const yy=pad.t+(1-normalized)*(h-pad.t-pad.b);if(i===0)ctx.moveTo(x,yy);else ctx.lineTo(x,yy)});
     ctx.stroke();ctx.restore();
     ctx.fillStyle='#9aa9bd';ctx.font='10px Tahoma';ctx.fillText('BTC · روند نسبی',pad.l+6,pad.t+13);
   }
 }
 const targetColors=['#38bdf8','#a78bfa','#f59e0b','#fb7185'];
 const riskMarks=targets.map((price,i)=>({price,label:i===3?'هدف نهایی':'T'+(i+1),color:targetColors[i]}));
 if(Number.isFinite(stop))riskMarks.push({price:stop,label:'STOP',color:'#f87171'});
 riskMarks.forEach(mark=>{
   const yy=y(mark.price);if(!Number.isFinite(yy))return;
   ctx.save();ctx.strokeStyle=mark.color;ctx.fillStyle=mark.color;ctx.lineWidth=1.6;
   ctx.setLineDash(risk.status==='confirmed'?[7,4]:[2,5]);
   ctx.beginPath();ctx.moveTo(pad.l,yy);ctx.lineTo(w-pad.r+2,yy);ctx.stroke();ctx.setLineDash([]);
   if(risk.status!=='confirmed'){ctx.beginPath();ctx.arc(w-pad.r-3,yy,3,0,Math.PI*2);ctx.fill()}
   mark.trueY=yy;mark.labelText=mark.label+' '+fmt(mark.price);
   ctx.restore();
 });
 // Move only label boxes to prevent overlap; the price lines stay on their exact y coordinates.
 const ordered=riskMarks.filter(m=>Number.isFinite(m.trueY)).sort((a,b)=>a.trueY-b.trueY);
 const minGap=17,top=pad.t+10,bottom=h-pad.b-2;
 ordered.forEach((m,i)=>{m.labelY=Math.max(top,m.trueY);if(i)m.labelY=Math.max(m.labelY,ordered[i-1].labelY+minGap)});
 if(ordered.length&&ordered[ordered.length-1].labelY>bottom){
   ordered[ordered.length-1].labelY=bottom;
   for(let i=ordered.length-2;i>=0;i--)ordered[i].labelY=Math.min(ordered[i].labelY,ordered[i+1].labelY-minGap);
 }
 ordered.forEach(m=>{
   ctx.save();ctx.font='bold 10px Tahoma';ctx.textAlign='left';
   const labelX=w-pad.r+7,labelW=ctx.measureText(m.labelText).width+9;
   ctx.strokeStyle=m.color;ctx.globalAlpha=.7;ctx.setLineDash([2,3]);
   ctx.beginPath();ctx.moveTo(w-pad.r+2,m.trueY);ctx.lineTo(labelX-4,m.labelY-3);ctx.stroke();
   ctx.globalAlpha=.92;ctx.fillStyle='#0b1628';ctx.fillRect(labelX-3,m.labelY-12,labelW,15);
   ctx.globalAlpha=1;ctx.fillStyle=m.color;ctx.fillText(m.labelText,labelX,m.labelY);
   ctx.restore();
 });
 if(marker&&marker.show){const v=data[data.length-1],x=pad.l+(data.length-.5)*step,yy=marker.signal==='LONG'?y(v.low)-16:y(v.high)+16;ctx.fillStyle=marker.signal==='LONG'?'#36d399':'#fb7185';ctx.beginPath();ctx.arc(x,yy,7,0,Math.PI*2);ctx.fill();ctx.font='bold 12px Tahoma';ctx.fillText(marker.signal==='LONG'?'▲ LONG':'▼ SHORT',Math.max(8,x-65),marker.signal==='LONG'?yy-12:yy+22)}
 const last=data[data.length-1];ctx.fillStyle='#dbeafe';ctx.fillText('آخرین قیمت: '+fmt(last.close),pad.l, h-6);
}
let signalSnapshot=null;
async function loadSignals(tf,requestId){
 const r=await fetch('/v1/signals?timeframe='+encodeURIComponent(tf)+providerQuery());if(!r.ok)throw Error('سیگنال‌ها: HTTP '+r.status);const data=await r.json();if(requestId!==viewRequestId)return;signalSnapshot={timeframe:tf,providerMode,data};const list=data.signals||[];
 $('cards').innerHTML=list.map(x=>{
   const d=x.decision||{},risk=x.risk_management||{},targets=Array.isArray(risk.targets)?risk.targets:[];
   const sig=d.signal||'UNAVAILABLE',cl=['LONG','SHORT','WAIT'].includes(sig)?sig:'WAIT';
   const value=v=>v==null||!Number.isFinite(Number(v))?'—':fmt(v);
   return '<article class="card cardbutton '+(x.asset===$('asset').value?'active':'')+'" data-asset="'+x.asset+'" onclick="selectAsset(this.dataset.asset)">'+
     '<div class="meta"><span>'+x.asset+'</span><span class="badge">'+tf+'</span></div>'+
     '<div class="signal '+cl+'">'+sig+'</div>'+
     '<div class="meta"><span>قیمت</span><b data-live-price="'+x.asset+'">'+value(x.price)+'</b></div>'+
     '<div class="meta"><span>قدرت تکنیکال</span><b>'+(d.confidence==null?'—':d.confidence+'/100')+'</b></div>'+
     '<div class="meta"><span>تارگت یک</span><b class="target-value">'+value(targets[0])+'</b></div>'+
     '<div class="meta"><span>استاپ</span><b class="stop-value">'+value(risk.stop_loss)+'</b></div>'+
     '<div class="meta"><span>تارگت دو</span><b class="target-value">'+value(targets[1])+'</b></div>'+
     '<div class="meta"><span>تارگت سه</span><b class="target-value">'+value(targets[2])+'</b></div>'+
     '<div class="meta"><span>هدف نهایی</span><b class="target-value">'+value(targets[3])+'</b></div>'+
     '<div class="meta"><span>وضعیت سطوح</span><b>'+(risk.status==='confirmed'?'تأییدشده':risk.status==='preview'?'احتمالی':'ناموجود')+'</b></div>'+
   '</article>';
 }).join('');
 $('rows').innerHTML='<table><thead><tr><th>دارایی</th><th>تایم‌فریم</th><th>سیگنال</th><th>امتیاز</th><th>توافق بالاتر</th><th>وضعیت</th></tr></thead><tbody>'+list.map(x=>{const d=x.decision||{};return '<tr><td>'+x.asset+'</td><td>'+tf+'</td><td class="'+(d.signal||'WAIT')+'">'+(d.signal||'—')+'</td><td>'+(d.score??'—')+'</td><td>'+(d.higher_timeframe_agreement==null?'—':Math.round(d.higher_timeframe_agreement*100)+'٪')+'</td><td>'+(x.status==='available'?'آماده':'ناموجود')+'</td></tr>'}).join('')+'</tbody></table>';
 $('updated').textContent='آخرین به‌روزرسانی: '+new Date().toLocaleString('fa-IR');
}
async function loadChart(tf,requestId){
 const asset=$('asset').value;$('chartTitle').textContent='نمودار '+asset+' · '+tf;
 $('markerState').textContent='در حال ارزیابی سیگنال قوی';
 let kd=null,a=null,bd=null;
 const cached=signalSnapshot&&signalSnapshot.timeframe===tf&&signalSnapshot.providerMode===providerMode
   ?(signalSnapshot.data.signals||[]).find(x=>x.asset===asset):null;
 if(cached&&Array.isArray(cached.candles)&&cached.candles.length){
   kd={candles:cached.candles,provider:cached.provider,provider_errors:cached.provider_errors||[]};
   a=cached;
   if(asset!=='BTC'){
     const br=await fetch('/v1/klines/BTC?timeframe='+tf+'&limit=250'+providerQuery());
     if(!br.ok)throw Error('داده نمودار BTC: HTTP '+br.status);
     bd=await br.json();
   }
 }else{
   const requests=[fetch('/v1/klines/'+asset+'?timeframe='+tf+'&limit=250'+providerQuery()),fetch('/v1/analysis/'+asset+'?timeframe='+tf+providerQuery())];
   if(asset!=='BTC')requests.push(fetch('/v1/klines/BTC?timeframe='+tf+'&limit=250'+providerQuery()));
   const responses=await Promise.all(requests);const [kr,ar,br]=responses;
   if(!kr.ok)throw Error('کندل‌ها: HTTP '+kr.status);if(!ar.ok)throw Error('تحلیل: HTTP '+ar.status);
   if(br&&!br.ok)throw Error('داده نمودار BTC: HTTP '+br.status);
   kd=await kr.json();a=await ar.json();bd=br?await br.json():null;
 }
 if(requestId!==viewRequestId)return;candleData=kd.candles||[];btcLineData=bd?.candles||[];
 const d=a.decision||{},ml=a.ml_analysis||{},risk=a.risk_management||{};
 const strong=risk.status==='confirmed'&&['LONG','SHORT'].includes(d.signal);
 const marker={show:strong,signal:d.signal};
 $('markerState').textContent=strong?'سیگنال تأیید شد · چهار تارگت به شکل خط':'تارگت‌های احتمالی · چهار نقطه رنگی';
 $('markerState').className='badge '+(strong?'strong':'weak');
 $('chartSub').textContent='قیمت '+fmt(candleData[candleData.length-1]?.close||0)+' · منبع '+kd.provider;
 $('chartNote').textContent='منبع داده: '+kd.provider+'. '+(kd.provider_errors?.length?'یک منبع در دسترس نبود؛ داده منبع فعال استفاده شد. ':'')+(asset!=='BTC'?'خط کم‌رنگ BTC روند نسبی بیت‌کوین را نشان می‌دهد و مقیاس قیمت جداگانه ندارد. ':'')+(strong?'سیگنال '+d.signal+' تأیید شد؛ چهار تارگت فعال به‌صورت خطوط افقی نمایش داده می‌شوند.':'چهار سطح تارگت احتمالی به‌صورت نقطه رنگی نمایش داده می‌شوند؛ با تأیید سیگنال قوی به خط افقی تبدیل خواهند شد.');
 drawChart(marker,risk);
}
function selectAsset(a){$('asset').value=a;refreshChart()}
async function refreshChart(){const requestId=++viewRequestId;const tf=$('tf').value;try{await loadChart(tf,requestId)}catch(e){if(requestId!==viewRequestId)return;$('markerState').textContent='خطا در نمودار';$('chartNote').textContent=e.message;drawChart(null)}}
let timeframeRefreshTimer=null;\nfunction scheduleTimeframeRefresh(){if(timeframeRefreshTimer)clearTimeout(timeframeRefreshTimer);const seconds={'5m':300,'15m':900,'1h':900,'4h':900,'1d':900,'1w':900}[$('tf').value]||900;$('updated').textContent='به‌روزرسانی بعدی تحلیل و تارگت‌ها: '+Math.ceil(seconds/60)+' دقیقه دیگر';timeframeRefreshTimer=setTimeout(async()=>{await refreshAll();},seconds*1000);}\nasync function refreshAll(){const requestId=++viewRequestId;const tf=$('tf').value;$('chartTitle').textContent='نمودار '+$('asset').value+' · '+tf;$('chartSub').textContent='در حال دریافت کندل‌های '+tf+' ...';$('markerState').textContent='در حال به‌روزرسانی';try{await loadSignals(tf,requestId)}catch(e){if(requestId===viewRequestId)$('cards').innerHTML='<div class="card empty">'+e.message+'</div>'}if(requestId!==viewRequestId)return;try{await loadChart(tf,requestId)}catch(e){if(requestId===viewRequestId){$('markerState').textContent='خطا در نمودار';$('chartNote').textContent=e.message;drawChart(null)}}scheduleTimeframeRefresh();}\nlet livePricePollBusy=false;
let livePriceLastSuccess=0;
function updateLiveChart(q){
 if($('asset').value!==q.asset||!candleData.length)return;
 const seconds={'5m':300,'15m':900,'1h':3600,'4h':14400,'1d':86400,'1w':604800}[$('tf').value]||3600;
 const bucket=Math.floor(q.timestamp/seconds)*seconds;
 let last=candleData[candleData.length-1];
 if(last.time>bucket)return;
 if(last.time<bucket){
  const open=Number(last.close);
  last={time:bucket,open,high:Math.max(open,q.price),low:Math.min(open,q.price),close:q.price,volume:0};
  candleData.push(last);
  if(candleData.length>250)candleData.shift();
 }else{
  last.high=Math.max(Number(last.high),q.price);
  last.low=Math.min(Number(last.low),q.price);
  last.close=q.price;
 }
 $('chartSub').textContent='قیمت زنده '+fmt(q.price)+' · '+q.provider+' · کندل در حال تشکیل';
 drawChart();
}
async function refreshLivePrices(){
 if(livePricePollBusy)return;
 livePricePollBusy=true;
 try{
  const assets=['BTC','DOGE','ZEC','PEPE'];
  const results=await Promise.allSettled(assets.map(async asset=>{
   const response=await fetch('/v1/market/'+asset+'?'+providerQuery().slice(1),{cache:'no-store'});
   if(!response.ok)throw new Error('HTTP '+response.status);
   const quote=await response.json();
   const price=Number(quote.price);
   if(!Number.isFinite(price)||price<=0)throw new Error('Invalid quote');
   return {asset,price,provider:quote.provider,timestamp:Number(quote.timestamp)||Math.floor(Date.now()/1000)};
  }));
  let successes=0;
  for(const result of results){
   if(result.status!=='fulfilled')continue;
   const q=result.value;successes++;
   updateLiveChart(q);
   const el=document.querySelector('[data-live-price="'+q.asset+'"]');
   if(el)el.textContent=fmt(q.price);
   if($('asset').value===q.asset){
    $('chartSub').textContent='قیمت زنده '+fmt(q.price)+' · '+q.provider+' · آخرین دریافت '+new Date(q.timestamp*1000).toLocaleTimeString('fa-IR');
   }
  }
  if(successes){
   livePriceLastSuccess=Date.now();
   $('updated').textContent='آخرین دریافت موفق قیمت: '+new Date(livePriceLastSuccess).toLocaleString('fa-IR')+' · '+successes+'/4 دارایی';
  }else{
   $('updated').textContent='قیمت زنده دریافت نشد؛ داده قبلی ممکن است قدیمی باشد.';
  }
 }catch(error){
  $('updated').textContent='خطا در دریافت قیمت زنده؛ داده قبلی ممکن است قدیمی باشد.';
 }finally{livePricePollBusy=false}
}
$('tf').addEventListener('change',refreshAll);$('asset').addEventListener('change',refreshChart);
const savedProviderMode=localStorage.getItem('arslanProviderMode')||'binance';
$('binanceToggle').checked=savedProviderMode!=='nobitex';$('nobitexToggle').checked=savedProviderMode!=='binance';
providerMode=selectedProviderMode();
$('binanceToggle').addEventListener('change',syncProviderMode);$('nobitexToggle').addEventListener('change',syncProviderMode);
refreshProviderHealth();setInterval(refreshProviderHealth,30000);
const chart=$('priceChart');
function setChartZoom(next,anchor=0.5){
 const previous=chartWindow;chartWindow=Math.max(15,Math.min(250,Math.round(next)));
 const anchorIndex=Math.max(0,candleData.length-chartOffset-previous*(1-anchor));
 const newEnd=Math.round(anchorIndex+chartWindow*(1-anchor));
 chartOffset=Math.max(0,Math.min(Math.max(0,candleData.length-chartWindow),candleData.length-newEnd));
 drawChart();
}
function pointerDistance(a,b){return Math.hypot(a.x-b.x,a.y-b.y)}
function pointerMidpoint(a,b){return (a.x+b.x)/2}
chart.addEventListener('pointerdown',e=>{
 e.preventDefault();chart.setPointerCapture(e.pointerId);
 activePointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
 if(activePointers.size===2){
   const pts=[...activePointers.values()],rect=chart.getBoundingClientRect();
   pinchState={distance:pointerDistance(pts[0],pts[1]),window:chartWindow,anchor:Math.max(0,Math.min(1,(pointerMidpoint(pts[0],pts[1])-rect.left)/Math.max(1,rect.width)))};
   dragStart=null;
 }else if(activePointers.size===1){
   dragStart={x:e.clientX,offset:chartOffset};
 }
 chart.style.cursor=activePointers.size>1?'zoom-in':'grabbing';
});
chart.addEventListener('pointermove',e=>{
 if(!activePointers.has(e.pointerId))return;
 e.preventDefault();activePointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
 if(activePointers.size>=2&&pinchState){
   const pts=[...activePointers.values()],distance=pointerDistance(pts[0],pts[1]);
   if(pinchState.distance>0)setChartZoom(pinchState.window*(pinchState.distance/Math.max(1,distance)),pinchState.anchor);
 }else if(activePointers.size===1&&dragStart){
   const delta=e.clientX-dragStart.x,step=chart.clientWidth/chartWindow;
   chartOffset=Math.max(0,Math.min(Math.max(0,candleData.length-chartWindow),Math.round(dragStart.offset+delta/Math.max(1,step))));
   drawChart();
 }
},{passive:false});
function releasePointer(e){
 activePointers.delete(e.pointerId);
 if(activePointers.size<2)pinchState=null;
 if(activePointers.size===1){
   const remaining=[...activePointers.values()][0];dragStart={x:remaining.x,offset:chartOffset};
 }else if(activePointers.size===0)dragStart=null;
 chart.style.cursor=activePointers.size?'grabbing':'grab';
}
chart.addEventListener('pointerup',releasePointer);chart.addEventListener('pointercancel',releasePointer);
$('zoomIn').addEventListener('click',()=>setChartZoom(chartWindow/1.35));
$('zoomOut').addEventListener('click',()=>setChartZoom(chartWindow*1.35));
$('zoomReset').addEventListener('click',()=>{chartWindow=Math.min(100,candleData.length||100);chartOffset=0;drawChart()});
const fullscreenButton=$('fullscreenToggle');
function toggleChartFullscreen(){
 const box=document.querySelector('.chartbox');
 const active=box.classList.toggle('chart-fullscreen-fallback');
 fullscreenButton.textContent=active?'خروج از تمام‌صفحه':'تمام‌صفحه';
 setTimeout(()=>drawChart(),80);
}
fullscreenButton.addEventListener('click',toggleChartFullscreen);

chart.addEventListener('wheel',e=>{e.preventDefault();setChartZoom(chartWindow*(e.deltaY>0?1.15:0.87),Math.max(0,Math.min(1,(e.clientX-chart.getBoundingClientRect().left)/Math.max(1,chart.clientWidth))))},{passive:false});
window.addEventListener('resize',()=>drawChart());refreshAll();refreshLivePrices();setInterval(refreshLivePrices,5000);
</script></body></html>
"""


@app.get("/")
def root():
    return {
        "system": "ARSALAN AI",
        "status": "online",
        "version": VERSION,
        "description": "Multi-timeframe market analysis and decision engine",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "system": "ARSALAN AI",
        "version": VERSION,
        "timestamp": int(time.time()),
    }


@app.get("/v1/assets")
def get_assets():
    return {"assets": list(ASSETS.keys()), "timeframes": TIMEFRAMES}


@app.get("/v1/providers")
def get_providers():
    with state_lock:
        state = system_state.copy()
    return {"providers": ["Binance", "Nobitex"], "default_mode": "binance",
            "supported_modes": ["binance", "nobitex", "combined"], "state": state}


@app.get("/v1/providers/health")
def provider_health():
    def check_one(provider, asset):
        try:
            if provider == "binance":
                get_binance_price(ASSETS[asset]["binance"])
            else:
                get_nobitex_price(ASSETS[asset]["nobitex"])
                get_nobitex_usdt_rate()
            return {"asset": asset, "available": True}
        except Exception as error:
            return {"asset": asset, "available": False, "error": str(error)}
    result = {}
    for provider in ("binance", "nobitex"):
        with ThreadPoolExecutor(max_workers=4) as executor:
            checks = list(executor.map(lambda asset: check_one(provider, asset), ASSETS.keys()))
        result[provider] = {"available": all(x["available"] for x in checks),
                            "assets": checks, "checked_at": int(time.time())}
        if provider == "nobitex":
            result[provider]["iran_proxy_configured"] = bool(NOBITEX_PROXY_URL)
        with state_lock:
            system_state[provider + "_available"] = result[provider]["available"]
    return result


@app.get("/v1/market/{asset}")
def market(asset: str, provider_mode: str = Query(default="binance", alias="providers")):
    asset = asset.upper()
    if asset not in ASSETS:
        raise HTTPException(status_code=404, detail="Unsupported asset")
    return {"system": "ARSALAN AI", **get_market_data(asset, provider_mode)}


@app.get("/v1/analysis/{asset}")
def analysis(asset: str, timeframe: str = Query(default="1h"), provider_mode: str = Query(default="binance", alias="providers")):
    asset = asset.upper()
    if asset not in ASSETS:
        raise HTTPException(status_code=404, detail="Unsupported asset")
    if timeframe not in TIMEFRAMES:
        raise HTTPException(status_code=400, detail="Unsupported timeframe")
    return analyze_market(asset, timeframe, provider_mode=provider_mode)


@app.get("/v1/ml/{asset}")
def ml_analysis(asset: str, timeframe: str = Query(default="1h"),
                provider_mode: str = Query(default="binance", alias="providers"),
                refresh: bool = Query(default=False)):
    asset = asset.upper()
    if asset not in ASSETS:
        raise HTTPException(status_code=404, detail="Unsupported asset")
    if timeframe not in TIMEFRAMES:
        raise HTTPException(status_code=400, detail="Unsupported timeframe")
    try:
        frame, selected_provider, provider_errors = get_market_candles(
            asset, timeframe, limit=1000, provider_mode=provider_mode
        )
        return {
            "system": "ARSALAN AI",
            "version": VERSION,
            "asset": asset,
            "timeframe": timeframe,
            "provider": selected_provider,
            "provider_errors": provider_errors,
            "ml_analysis": analyze_with_ml(
                asset, timeframe, frame, force_refresh=refresh, provider=selected_provider
            ),
        }
    except Exception as error:
        logger.exception("ML analysis failed for %s %s", asset, timeframe)
        raise HTTPException(status_code=503, detail="ML analysis unavailable")

@app.get("/v1/signals")
def signals(timeframe: str = Query(default="1h"), provider_mode: str = Query(default="binance", alias="providers")):
    if timeframe not in TIMEFRAMES:
        raise HTTPException(status_code=400, detail="Unsupported timeframe")

    def analyze_one(asset):
        try:
            result = analyze_market(asset, timeframe, include_ml=True, provider_mode=provider_mode)
            return {
                "asset": asset,
                "timeframe": timeframe,
                "decision": result["decision"],
                "price": result["market"]["price"],
                "provider": result["provider"],
                "provider_errors": result["provider_errors"],
                "risk_management": result["risk_management"],
                "ml_analysis": result["ml_analysis"],
                "candles": result["candles"],
                "status": "available",
            }
        except HTTPException as error:
            return {
                "asset": asset,
                "timeframe": timeframe,
                "status": "unavailable",
                "error": error.detail,
            }
        except Exception:
            logger.exception("Signal generation failed for %s %s", asset, timeframe)
            return {
                "asset": asset,
                "timeframe": timeframe,
                "status": "unavailable",
                "error": "Signal generation failed",
            }

    # Analyze the four supported assets concurrently so one slow market-data
    # request does not hold up every signal card in the dashboard.
    with ThreadPoolExecutor(max_workers=min(4, len(ASSETS))) as executor:
        results = list(executor.map(analyze_one, ASSETS.keys()))

    return {
        "system": "ARSALAN AI",
        "version": VERSION,
        "timeframe": timeframe,
        "signals": results,
        "timestamp": int(time.time()),
    }


@app.get("/v1/system")
def system_info():
    with state_lock:
        state = system_state.copy()

    return {
        "name": "ARSALAN AI",
        "version": VERSION,
        "status": "operational" if state["last_error"] is None else "degraded",
        "backend": "FastAPI",
        "providers": ["Binance", "Nobitex"],
        "provider_modes": ["binance", "nobitex", "combined"],
        "fallback_scope": "selectable_live_price_and_ohlc",
        "assets": list(ASSETS.keys()),
        "timeframes": TIMEFRAMES,
        "higher_timeframe_map": HIGHER_TIMEFRAMES,
        "technical_indicators": ["RSI", "EMA", "MACD", "ATR"],
        "signal_types": ["LONG", "SHORT", "WAIT"],
        "provider_state": state,
        "timestamp": int(time.time()),
    }


# ==========================================
# END OF ARSALAN AI CORE
# ==========================================
