from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query

app = FastAPI(
    title="ARSLAN PLUS Intelligence API",
    version="0.2.0",
    description="Isolated market-data and research API. No live trading is enabled.",
)

BINANCE_URL = "https://api.binance.com/api/v3/klines"
NOBITEX_URL = "https://apiv2.nobitex.ir/market/udf/history"
TIMEFRAMES = {"5m": "5m", "15m": "15m", "1h": "1h", "4h": "4h", "1d": "1d", "1w": "1w"}
NOBITEX_RESOLUTION = {"5m": "5", "15m": "15", "1h": "60", "4h": "240", "1d": "D"}
SYMBOL_RE = re.compile(r"^[A-Z0-9]{5,20}$")


def _number(value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite numeric value")
    return result


def _validate_candles(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        raise ValueError("provider returned no candles")
    clean = []
    previous = -1
    for row in rows:
        ts = int(row["timestamp"])
        o, h, low, c, v = (_number(row[k]) for k in ("open", "high", "low", "close", "volume"))
        if ts <= previous:
            raise ValueError("timestamps are not strictly increasing")
        if min(o, h, low, c) <= 0 or v < 0:
            raise ValueError("non-positive price or negative volume")
        if low > min(o, c) or h < max(o, c) or low > h:
            raise ValueError("invalid OHLC relationship")
        previous = ts
        clean.append({
            "timestamp": ts, "open": o, "high": h, "low": low,
            "close": c, "volume": v,
        })
    return clean


async def _binance(symbol: str, interval: str, limit: int) -> list[dict[str, Any]]:
    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(BINANCE_URL, params={
            "symbol": symbol, "interval": interval, "limit": limit,
        })
        response.raise_for_status()
        payload = response.json()
    rows = [{
        "timestamp": int(item[0]),
        "open": item[1], "high": item[2], "low": item[3],
        "close": item[4], "volume": item[5],
    } for item in payload]
    return _validate_candles(rows)


async def _nobitex(symbol: str, timeframe: str, limit: int) -> list[dict[str, Any]]:
    resolution = NOBITEX_RESOLUTION.get(timeframe)
    if resolution is None:
        raise ValueError(f"Nobitex fallback does not support timeframe {timeframe}")
    now = int(datetime.now(timezone.utc).timestamp())
    async with httpx.AsyncClient(timeout=12.0) as client:
        response = await client.get(NOBITEX_URL, params={
            "symbol": symbol, "resolution": resolution,
            "to": now, "countback": limit,
        })
        response.raise_for_status()
        payload = response.json()
    if payload.get("s") != "ok":
        raise ValueError(f"Nobitex returned status {payload.get('s', 'unknown')}")
    keys = ("t", "o", "h", "l", "c", "v")
    if any(k not in payload for k in keys):
        raise ValueError("Nobitex response is missing OHLCV fields")
    lengths = {len(payload[k]) for k in keys}
    if len(lengths) != 1:
        raise ValueError("Nobitex OHLCV arrays have different lengths")
    rows = [{
        "timestamp": int(payload["t"][i]) * 1000,
        "open": payload["o"][i], "high": payload["h"][i],
        "low": payload["l"][i], "close": payload["c"][i],
        "volume": payload["v"][i],
    } for i in range(len(payload["t"]))]
    return _validate_candles(rows)


@app.get("/")
def root():
    return {
        "system": "ARSLAN PLUS",
        "status": "research_scaffold",
        "market_data": "binance_primary_nobitex_fallback",
        "model_ready": False,
        "trading_enabled": False,
    }


@app.get("/health")
def health():
    return {"ok": True, "utc": datetime.now(timezone.utc).isoformat()}


@app.get("/v1/intelligence/status")
def intelligence_status():
    return {
        "feature_engine": "next",
        "predictive_model": "untrained",
        "decision": "WAIT",
        "reason": "Market data integration is being validated; no trained model is loaded.",
        "live_execution": False,
    }


@app.get("/v1/market/candles")
async def market_candles(
    symbol: str = Query("BTCUSDT", min_length=5, max_length=20),
    timeframe: str = Query("1h"),
    limit: int = Query(200, ge=20, le=500),
):
    symbol = symbol.upper()
    if not SYMBOL_RE.fullmatch(symbol):
        raise HTTPException(status_code=400, detail="Invalid symbol format")
    if timeframe not in TIMEFRAMES:
        raise HTTPException(status_code=400, detail=f"Unsupported timeframe. Use: {', '.join(TIMEFRAMES)}")

    primary_error = None
    try:
        candles = await _binance(symbol, TIMEFRAMES[timeframe], limit)
        provider = "binance"
    except Exception as exc:
        primary_error = f"{type(exc).__name__}: {str(exc)[:240]}"
        try:
            candles = await _nobitex(symbol, timeframe, limit)
            provider = "nobitex"
        except Exception as fallback_exc:
            raise HTTPException(status_code=502, detail={
                "message": "Both market data providers failed validation or were unavailable.",
                "binance_error": primary_error,
                "nobitex_error": f"{type(fallback_exc).__name__}: {str(fallback_exc)[:240]}",
            }) from fallback_exc

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "provider": provider,
        "fallback_used": provider == "nobitex",
        "primary_error": primary_error,
        "count": len(candles),
        "quality": "validated_ohlcv",
        "candles": candles,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }
