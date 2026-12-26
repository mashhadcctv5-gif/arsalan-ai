import time
import logging
import threading
from typing import Optional

import requests
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware


# ==========================================
# ARSALAN AI - CORE ENGINE
# ==========================================

VERSION = "2.0.0"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ARSALAN")

app = FastAPI(
    title="ARSALAN AI",
    description="Unified Intelligent Trading System",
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
    "BTC": {
        "binance": "BTCUSDT",
        "nobitex": "BTCIRT"
    },
    "DOGE": {
        "binance": "DOGEUSDT",
        "nobitex": "DOGEIRT"
    },
    "ZEC": {
        "binance": "ZECUSDT",
        "nobitex": "ZECIRT"
    },
    "PEPE": {
        "binance": "PEPEUSDT",
        "nobitex": "PEPEIRT"
    }
}

TIMEFRAMES = [
    "5m",
    "15m",
    "1h",
    "4h",
    "1d",
    "1w"
]

BINANCE_URL = "https://api.binance.com"
NOBITEX_URL = "https://api.nobitex.ir"

TIMEOUT = 12

session = requests.Session()

session.headers.update({
    "User-Agent": "ARSALAN-AI/2.0"
})

state_lock = threading.Lock()

system_state = {
    "last_provider": None,
    "last_success": None,
    "binance_available": None,
    "nobitex_available": None
}


# ==========================================
# SYSTEM UTILITIES
# ==========================================

def update_state(provider):

    with state_lock:

        system_state["last_provider"] = provider
        system_state["last_success"] = int(time.time())

        if provider == "Binance":
            system_state["binance_available"] = True

        if provider == "Nobitex":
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
        timeout=TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    return validate_price(data["price"])


def get_binance_klines(
    symbol,
    interval,
    limit=200
):

    response = session.get(
        f"{BINANCE_URL}/api/v3/klines",
        params={
            "symbol": symbol,
            "interval": interval,
            "limit": limit
        },
        timeout=TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    if not isinstance(data, list) or len(data) < 50:
        raise ValueError("Insufficient historical market data")

    frame = pd.DataFrame(
        data,
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore"
        ]
    )

    for column in [
        "open",
        "high",
        "low",
        "close",
        "volume"
    ]:

        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce"
        )

    frame = frame.dropna()

    if len(frame) < 50:
        raise ValueError("Invalid historical data")

    return frame


# ==========================================
# NOBITEX BACKUP DATA
# ==========================================

def get_nobitex_price(symbol):

    response = session.get(
        f"{NOBITEX_URL}/v2/orderbook/{symbol}",
        timeout=TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    bids = data.get("bids", [])
    asks = data.get("asks", [])

    if not bids or not asks:
        raise ValueError("Nobitex orderbook unavailable")

    bid = validate_price(bids[0][0])
    ask = validate_price(asks[0][0])

    if ask < bid:
        raise ValueError("Invalid orderbook")

    return (bid + ask) / 2


# ==========================================
# UNIFIED MARKET DATA ENGINE
# ==========================================

def get_market_data(asset):

    symbols = ASSETS[asset]

    try:

        price = get_binance_price(
            symbols["binance"]
        )

        update_state("Binance")

        return {
            "asset": asset,
            "price": price,
            "currency": "USDT",
            "provider": "Binance",
            "fallback": False,
            "timestamp": int(time.time())
        }

    except Exception as error:

        logger.warning(
            "Binance unavailable: %s",
            error
        )

        with state_lock:
            system_state["binance_available"] = False

    try:

        price = get_nobitex_price(
            symbols["nobitex"]
        )

        update_state("Nobitex")

        return {
            "asset": asset,
            "price": price,
            "currency": "IRT",
            "provider": "Nobitex",
            "fallback": True,
            "timestamp": int(time.time())
        }

    except Exception as error:

        logger.error(
            "All market providers failed: %s",
            error
        )

        with state_lock:
            system_state["nobitex_available"] = False

        raise HTTPException(
            status_code=503,
            detail="All market data providers unavailable"
        )


# ==========================================
# TECHNICAL ANALYSIS ENGINE
# ==========================================

def calculate_indicators(frame):

    close = frame["close"]
    high = frame["high"]
    low = frame["low"]

    # EMA

    ema_9 = close.ewm(
        span=9,
        adjust=False
    ).mean()

    ema_21 = close.ewm(
        span=21,
        adjust=False
    ).mean()

    ema_50 = close.ewm(
        span=50,
        adjust=False
    ).mean()

    ema_200 = close.ewm(
        span=200,
        adjust=False
    ).mean()

    # RSI

    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    rsi = 100 - (100 / (1 + rs))

    # FIXED RSI FILLNA ERROR

    rsi = rsi.fillna(50.0)

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain > 0),
        100.0
    )

    # MACD

    macd_fast = close.ewm(
        span=12,
        adjust=False
    ).mean()

    macd_slow = close.ewm(
        span=26,
        adjust=False
    ).mean()

    macd = macd_fast - macd_slow

    signal = macd.ewm(
        span=9,
        adjust=False
    ).mean()

    histogram = macd - signal

    # ATR

    previous_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    atr = tr.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    values = {
        "price": close.iloc[-1],
        "ema_9": ema_9.iloc[-1],
        "ema_21": ema_21.iloc[-1],
        "ema_50": ema_50.iloc[-1],
        "ema_200": ema_200.iloc[-1],
        "rsi": rsi.iloc[-1],
        "macd": macd.iloc[-1],
        "macd_signal": signal.iloc[-1],
        "macd_histogram": histogram.iloc[-1],
        "atr": atr.iloc[-1]
    }

    for key, value in values.items():

        values[key] = float(value)

        if not np.isfinite(values[key]):
            raise ValueError(
                f"Invalid indicator: {key}"
            )

    return values


# ==========================================
# SIGNAL GENERATION ENGINE
# ==========================================

def generate_signal(indicators):

    score = 0

    price = indicators["price"]

    rsi = indicators["rsi"]

    # EMA TREND

    if indicators["ema_9"] > indicators["ema_21"]:
        score += 1

    else:
        score -= 1

    if indicators["ema_21"] > indicators["ema_50"]:
        score += 1

    else:
        score -= 1

    if price > indicators["ema_200"]:
        score += 1

    else:
        score -= 1

    # RSI

    if 50 <= rsi < 70:
        score += 1

    elif 30 < rsi < 50:
        score -= 1

    elif rsi >= 70:
        score -= 1

    elif rsi <= 30:
        score += 1

    # MACD

    if (
        indicators["macd"]
        > indicators["macd_signal"]
    ):
        score += 1

    else:
        score -= 1

    # SIGNAL

    if score >= 3:

        signal = "LONG"

    elif score <= -3:

        signal = "SHORT"

    else:

        signal = "WAIT"

    confidence = min(
        95,
        int(50 + abs(score) * 9)
    )

    return {
        "signal": signal,
        "score": score,
        "confidence": confidence
    }


# ==========================================
# RISK MANAGEMENT
# ==========================================

def calculate_risk(indicators, signal):

    price = indicators["price"]

    atr = indicators["atr"]

    if signal == "LONG":

        stop_loss = price - (atr * 1.5)

        target_1 = price + (atr * 2)

        target_2 = price + (atr * 3)

        target_3 = price + (atr * 4)

    elif signal == "SHORT":

        stop_loss = price + (atr * 1.5)

        target_1 = price - (atr * 2)

        target_2 = price - (atr * 3)

        target_3 = price - (atr * 4)

    else:

        return {
            "entry": None,
            "stop_loss": None,
            "targets": []
        }

    return {
        "entry": price,
        "stop_loss": stop_loss,
        "targets": [
            target_1,
            target_2,
            target_3
        ]
    }


# ==========================================
# ANALYSIS ENGINE
# ==========================================

def analyze_market(asset, timeframe):

    symbol = ASSETS[asset]["binance"]

    try:

        frame = get_binance_klines(
            symbol,
            timeframe,
            limit=250
        )

        indicators = calculate_indicators(
            frame
        )

        signal_data = generate_signal(
            indicators
        )

        risk = calculate_risk(
            indicators,
            signal_data["signal"]
        )

        return {
            "system": "ARSALAN AI",
            "version": VERSION,
            "asset": asset,
            "timeframe": timeframe,
            "provider": "Binance",
            "timestamp": int(time.time()),

            "market": {
                "price": indicators["price"]
            },

            "indicators": {
                "RSI": indicators["rsi"],

                "EMA_9": indicators["ema_9"],

                "EMA_21": indicators["ema_21"],

                "EMA_50": indicators["ema_50"],

                "EMA_200": indicators["ema_200"],

                "MACD": indicators["macd"],

                "MACD_signal": indicators["macd_signal"],

                "MACD_histogram": indicators[
                    "macd_histogram"
                ],

                "ATR": indicators["atr"]
            },

            "decision": signal_data,

            "risk_management": risk,

            "data_status": "valid"

        }

    except Exception as error:

        logger.error(
            "Analysis failed: %s",
            error
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "Technical analysis unavailable. "
                "Historical Binance candles are required."
            )
        )


# ==========================================
# API ROUTES
# ==========================================

@app.get("/")
def root():

    return {
        "system": "ARSALAN AI",
        "status": "online",
        "version": VERSION,
        "description": "Unified Intelligent Trading System"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "system": "ARSALAN AI",
        "timestamp": int(time.time())
    }


@app.get("/v1/assets")
def get_assets():

    return {
        "assets": list(ASSETS.keys()),
        "timeframes": TIMEFRAMES
    }


@app.get("/v1/providers")
def get_providers():

    with state_lock:

        return {
            "primary": "Binance",
            "backup": "Nobitex",
            "automatic_fallback": True,
            "state": system_state.copy()
        }


@app.get("/v1/market/{asset}")
def market(asset: str):

    asset = asset.upper()

    if asset not in ASSETS:

        raise HTTPException(
            status_code=404,
            detail="Unsupported asset"
        )

    return {
        "system": "ARSALAN AI",
        **get_market_data(asset)
    }


@app.get("/v1/analysis/{asset}")
def analysis(
    asset: str,
    timeframe: str = Query(
        default="1h"
    )
):

    asset = asset.upper()

    if asset not in ASSETS:

        raise HTTPException(
            status_code=404,
            detail="Unsupported asset"
        )

    if timeframe not in TIMEFRAMES:

        raise HTTPException(
            status_code=400,
            detail="Unsupported timeframe"
        )

    return analyze_market(
        asset,
        timeframe
    )


@app.get("/v1/signals")
def signals(
    timeframe: str = Query(
        default="1h"
    )
):

    if timeframe not in TIMEFRAMES:

        raise HTTPException(
            status_code=400,
            detail="Unsupported timeframe"
        )

    results = []

    for asset in ASSETS:

        try:

            result = analyze_market(
                asset,
                timeframe
            )

            results.append({
                "asset": asset,
                "timeframe": timeframe,
                "decision": result["decision"],
                "price": result["market"]["price"]
            })

        except HTTPException as error:

            results.append({
                "asset": asset,
                "status": "unavailable",
                "error": error.detail
            })

    return {
        "system": "ARSALAN AI",
        "timeframe": timeframe,
        "signals": results,
        "timestamp": int(time.time())
    }


# ==========================================
# SYSTEM INFORMATION
# ==========================================

@app.get("/v1/system")
def system_info():

    with state_lock:

        state = system_state.copy()

    return {
        "name": "ARSALAN AI",
        "version": VERSION,
        "status": "operational",
        "backend": "FastAPI",
        "primary_provider": "Binance",
        "backup_provider": "Nobitex",
        "assets": list(ASSETS.keys()),
        "timeframes": TIMEFRAMES,
        "technical_indicators": [
            "RSI",
            "EMA",
            "MACD",
            "ATR"
        ],
        "signal_types": [
            "LONG",
            "SHORT",
            "WAIT"
        ],
        "provider_state": state,
        "timestamp": int(time.time())
    }


# ==========================================
# END OF ARSALAN AI CORE
# ==========================================
