from __future__ import annotations

import asyncio
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pathlib import Path
from zoneinfo import ZoneInfo

from .ml_engine import train_walk_forward, predict_from_artifact, is_compatible_artifact
from .indicator_engine import calculate_indicators
from .learning_engine import record_training_run, learning_status, record_signal_prediction, settle_signal_predictions, signal_learning_summary
from .backtest_engine import compare_strategies

app = FastAPI(
    title="ARSLAN PLUS Intelligence API",
    version="0.3.0",
    description="Isolated market-data and research API. No live trading is enabled.",
)

BINANCE_URL = "https://api.binance.com/api/v3/klines"
BINANCE_DATA_URL = "https://data-api.binance.vision/api/v3/klines"
NOBITEX_URL = "https://apiv2.nobitex.ir/market/udf/history"
TIMEFRAMES = {"5m": "5m", "15m": "15m", "1h": "1h", "4h": "4h", "1d": "1d", "1w": "1w"}
NOBITEX_RESOLUTION = {"5m": "5", "15m": "15", "1h": "60", "4h": "240", "1d": "D", "1w": "D"}
INTERVAL_MS = {"5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000, "1w": 604_800_000}
SYMBOL_RE = re.compile(r"^[A-Z0-9]{5,20}$")
ACTIVE_SYMBOLS = ("BTCUSDT", "DOGEUSDT", "ZECUSDT", "PEPEUSDT")
PRIMARY_TIMEFRAME = "15m"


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
        clean.append({"timestamp": ts, "open": o, "high": h, "low": low, "close": c, "volume": v})
    return clean


def _current_candle_open_ms(timeframe: str, now_ms: int | None = None) -> int:
    now_ms = int(now_ms if now_ms is not None else datetime.now(timezone.utc).timestamp() * 1000)
    if timeframe == "1w":
        now = datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc)
        monday = now.date() - timedelta(days=now.weekday())
        return int(datetime(monday.year, monday.month, monday.day, tzinfo=timezone.utc).timestamp() * 1000)
    interval_ms = INTERVAL_MS[timeframe]
    return (now_ms // interval_ms) * interval_ms


def _closed_candles(rows: list[dict[str, Any]], timeframe: str) -> list[dict[str, Any]]:
    # Provider candle opens can be timezone-aligned differently. A candle is
    # closed only after its full interval has elapsed, independent of UTC grid.
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    interval_ms = INTERVAL_MS[timeframe]
    return _validate_candles([
        row for row in rows
        if int(row["timestamp"]) + interval_ms <= now_ms
    ])


async def _binance(symbol: str, interval: str, limit: int) -> list[dict[str, Any]]:
    timeframe = interval
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    errors = []
    async with httpx.AsyncClient(timeout=10.0) as client:
        for endpoint in (BINANCE_URL, BINANCE_DATA_URL):
            try:
                response = await client.get(endpoint, params=params)
                response.raise_for_status()
                payload = response.json()
                rows = [{"timestamp": int(x[0]), "open": x[1], "high": x[2],
                         "low": x[3], "close": x[4], "volume": x[5]} for x in payload]
                return _closed_candles(rows, timeframe)
            except Exception as exc:
                errors.append(f"{endpoint}: {type(exc).__name__}: {str(exc)[:180]}")
    raise RuntimeError("Binance endpoints unavailable: " + " | ".join(errors))


async def _binance_history(symbol: str, timeframe: str, days: int) -> list[dict[str, Any]]:
    interval_ms = INTERVAL_MS[timeframe]
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    # Use exchange-aligned weekly boundaries and exclude every forming candle.
    end_ms = _current_candle_open_ms(timeframe, now_ms) - 1
    start_ms = end_ms - days * 86_400_000
    expected = days * 86_400_000 // interval_ms
    if expected > 50_000:
        raise HTTPException(status_code=400, detail=f"Requested window is too large ({expected} candles); maximum is 50000.")
    errors = []
    async with httpx.AsyncClient(timeout=15.0) as client:
        for endpoint in (BINANCE_URL, BINANCE_DATA_URL):
            rows: list[dict[str, Any]] = []
            cursor = start_ms
            try:
                for _ in range(51):
                    response = await client.get(
                        endpoint,
                        params={"symbol": symbol, "interval": TIMEFRAMES[timeframe],
                                "startTime": cursor, "endTime": end_ms, "limit": 1000},
                    )
                    response.raise_for_status()
                    payload = response.json()
                    if not payload:
                        break
                    page = [{"timestamp": int(x[0]), "open": x[1], "high": x[2],
                             "low": x[3], "close": x[4], "volume": x[5]} for x in payload]
                    rows.extend(page)
                    next_cursor = int(payload[-1][0]) + interval_ms
                    if next_cursor <= cursor or next_cursor > end_ms or len(payload) < 1000:
                        break
                    cursor = next_cursor
                unique = {int(row["timestamp"]): row for row in rows}
                return _closed_candles([unique[t] for t in sorted(unique)], timeframe)
            except Exception as exc:
                errors.append(f"{endpoint}: {type(exc).__name__}: {str(exc)[:180]}")
    raise RuntimeError("Binance historical endpoints unavailable: " + " | ".join(errors))


async def _nobitex(symbol: str, timeframe: str, limit: int) -> list[dict[str, Any]]:
    resolution = NOBITEX_RESOLUTION.get(timeframe)
    if resolution is None:
        raise ValueError(f"Nobitex fallback does not support timeframe {timeframe}")
    now = int(datetime.now(timezone.utc).timestamp())
    requested_countback = min(limit * 7 + 7, 20_000) if timeframe == "1w" else min(limit, 20_000)
    page_size = min(500, requested_countback)
    collected: dict[int, dict[str, Any]] = {}
    async with httpx.AsyncClient(timeout=12.0) as client:
        for page in range(1, max(2, math.ceil(requested_countback / page_size) + 1)):
            response = await client.get(
                NOBITEX_URL,
                params={
                    "symbol": symbol, "resolution": resolution, "to": now,
                    "countback": page_size, "page": page,
                },
            )
            response.raise_for_status()
            payload = response.json()
            if payload.get("s") != "ok":
                if page == 1:
                    raise ValueError(f"Nobitex returned status {payload.get('s', 'unknown')}")
                break
            keys = ("t", "o", "h", "l", "c", "v")
            if any(k not in payload for k in keys):
                raise ValueError("Nobitex response is missing OHLCV fields")
            lengths = {len(payload[k]) for k in keys}
            if len(lengths) != 1:
                raise ValueError("Nobitex OHLCV arrays have different lengths")
            page_rows = [
                {"timestamp": int(payload["t"][i]) * 1000, "open": payload["o"][i],
                 "high": payload["h"][i], "low": payload["l"][i],
                 "close": payload["c"][i], "volume": payload["v"][i]}
                for i in range(len(payload["t"]))
            ]
            if not page_rows:
                break
            previous_count = len(collected)
            for row in page_rows:
                collected[int(row["timestamp"])] = row
            if len(collected) == previous_count or len(page_rows) < page_size:
                break
    rows = [collected[t] for t in sorted(collected)]
    if timeframe == "1w":
        weekly: dict[int, dict[str, Any]] = {}
        tehran = ZoneInfo("Asia/Tehran")
        for row in rows:
            dt = datetime.fromtimestamp(int(row["timestamp"]) / 1000, tz=timezone.utc).astimezone(tehran)
            monday = dt.date() - timedelta(days=dt.weekday())
            local_open = datetime(monday.year, monday.month, monday.day, tzinfo=tehran)
            bucket = int(local_open.astimezone(timezone.utc).timestamp() * 1000)
            if bucket not in weekly:
                weekly[bucket] = {
                    "timestamp": bucket, "open": row["open"], "high": row["high"],
                    "low": row["low"], "close": row["close"], "volume": row["volume"],
                }
            else:
                bar = weekly[bucket]
                bar["high"] = max(float(bar["high"]), float(row["high"]))
                bar["low"] = min(float(bar["low"]), float(row["low"]))
                bar["close"] = row["close"]
                bar["volume"] = float(bar["volume"]) + float(row["volume"])
        rows = [weekly[key] for key in sorted(weekly)]
    return _closed_candles(rows, timeframe)


def _ema(values: list[float], period: int) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    if len(values) < period:
        return out
    seed = sum(values[:period]) / period
    out[period - 1] = seed
    alpha = 2.0 / (period + 1)
    current = seed
    for i in range(period, len(values)):
        current = alpha * values[i] + (1 - alpha) * current
        out[i] = current
    return out


def _rsi(closes: list[float], period: int = 14) -> float | None:
    if len(closes) <= period:
        return None
    changes = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [max(x, 0.0) for x in changes]
    losses = [max(-x, 0.0) for x in changes]
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for i in range(period, len(changes)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    return 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)


def _features(candles: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(candles)
    closes = [x["close"] for x in candles]
    highs = [x["high"] for x in candles]
    lows = [x["low"] for x in candles]
    volumes = [x["volume"] for x in candles]
    e12, e26, e20, e50 = (_ema(closes, p) for p in (12, 26, 20, 50))
    macd_line = [None if a is None or b is None else a - b for a, b in zip(e12, e26)]
    valid_macd = [x for x in macd_line if x is not None]
    signal_values = _ema(valid_macd, 9)
    macd_signal = signal_values[-1] if signal_values else None
    tr = []
    for i, c in enumerate(candles):
        tr.append(max(c["high"] - c["low"], abs(c["high"] - closes[i - 1]) if i else 0.0, abs(c["low"] - closes[i - 1]) if i else 0.0))
    atr = sum(tr[-14:]) / 14 if n >= 14 else None
    window = closes[-20:]
    bb_mid = sum(window) / 20 if n >= 20 else None
    bb_std = math.sqrt(sum((x - bb_mid) ** 2 for x in window) / 20) if bb_mid is not None else None
    bb_upper = bb_mid + 2 * bb_std if bb_mid is not None else None
    bb_lower = bb_mid - 2 * bb_std if bb_mid is not None else None
    vol_mean = sum(volumes[-20:]) / 20 if n >= 20 else None
    vol_ratio = volumes[-1] / vol_mean if vol_mean and vol_mean > 0 else None
    returns = (closes[-1] / closes[-2] - 1) if n >= 2 else None
    log_return = math.log(closes[-1] / closes[-2]) if n >= 2 else None

    # Confirmed pivots only: a pivot is emitted after two bars to its right have closed.
    pivots = []
    for i in range(2, n - 2):
        if highs[i] > max(highs[i - 2:i]) and highs[i] >= max(highs[i + 1:i + 3]):
            pivots.append({"type": "swing_high", "index": i, "price": highs[i], "confirmed_at": i + 2})
        if lows[i] < min(lows[i - 2:i]) and lows[i] <= min(lows[i + 1:i + 3]):
            pivots.append({"type": "swing_low", "index": i, "price": lows[i], "confirmed_at": i + 2})
    pivots.sort(key=lambda x: x["confirmed_at"])
    last_high = next((p for p in reversed(pivots) if p["type"] == "swing_high"), None)
    last_low = next((p for p in reversed(pivots) if p["type"] == "swing_low"), None)

    last = closes[-1]
    ema20 = e20[-1]
    ema50v = e50[-1]
    if ema20 is not None and ema50v is not None:
        if last > ema20 > ema50v:
            regime = "bull_trend"
        elif last < ema20 < ema50v:
            regime = "bear_trend"
        else:
            regime = "range_or_transition"
    else:
        regime = "insufficient_history"

    return {
        "sample_count": n,
        "returns": returns,
        "log_returns": log_return,
        "ema_12": e12[-1],
        "ema_20": ema20,
        "ema_26": e26[-1],
        "ema_50": ema50v,
        "rsi_14": _rsi(closes),
        "macd": macd_line[-1] if macd_line else None,
        "macd_signal": macd_signal,
        "macd_histogram": (macd_line[-1] - macd_signal) if macd_line and macd_line[-1] is not None and macd_signal is not None else None,
        "atr_14": atr,
        "bollinger_20": {"middle": bb_mid, "upper": bb_upper, "lower": bb_lower, "bandwidth": ((bb_upper - bb_lower) / bb_mid) if bb_mid else None},
        "volume_sma_20": vol_mean,
        "volume_ratio_20": vol_ratio,
        "market_regime": regime,
        "market_structure": {"last_confirmed_swing_high": last_high, "last_confirmed_swing_low": last_low},
        "feature_status": "ready" if n >= 50 else "partial_warmup",
        "model_status": "untrained",
        "decision": "WAIT",
        "note": "Descriptive features only; no trained prediction model or trading signal is active.",
    }


@app.get("/dashboard")
def dashboard():
    return FileResponse(Path(__file__).with_name("dashboard.html"), media_type="text/html")


@app.get("/")
def root():
    return {"system": "ARSLAN PLUS", "status": "research_scaffold", "market_data": "binance_primary_nobitex_fallback", "model_ready": False, "trading_enabled": False}


@app.get("/health")
def health():
    return {"ok": True, "utc": datetime.now(timezone.utc).isoformat()}


@app.get("/v1/market/assets")
def active_assets():
    return {
        "system": "ARSLAN PLUS",
        "active_symbols": list(ACTIVE_SYMBOLS),
        "primary_timeframe": PRIMARY_TIMEFRAME,
        "market_data": "binance_primary_nobitex_fallback",
        "research_enabled": True,
        "live_trading_enabled": False,
    }


def _latest_model_artifact(
    symbol: str,
    timeframe: str = PRIMARY_TIMEFRAME,
    provider: str | None = None,
) -> Path | None:
    folder = Path("/data/models/candidates")
    pattern = (
        f"{symbol}_{timeframe}_{str(provider).lower()}_*.joblib"
        if provider else f"{symbol}_{timeframe}_*.joblib"
    )
    candidates = sorted(
        folder.glob(pattern),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ) if folder.exists() else []
    return next((
        candidate for candidate in candidates
        if is_compatible_artifact(
            str(candidate), expected_provider=provider,
            expected_symbol=symbol, expected_timeframe=timeframe,
        )
    ), None)


@app.get("/v1/intelligence/status")
def intelligence_status():
    active = {}
    for symbol in ACTIVE_SYMBOLS:
        by_provider = {}
        for provider in ("binance", "nobitex"):
            artifact = _latest_model_artifact(symbol, PRIMARY_TIMEFRAME, provider)
            by_provider[provider] = {
                "status": "loaded_candidate_available" if artifact else "waiting_for_validated_candidate",
                "artifact": artifact.name if artifact else None,
            }
        any_artifact = any(item["artifact"] for item in by_provider.values())
        active[symbol] = {
            "status": "loaded_candidate_available" if any_artifact else "waiting_for_validated_candidate",
            "artifacts_by_provider": by_provider,
        }
    ready = any(item["status"] == "loaded_candidate_available" for item in active.values())
    return {"feature_engine": "implemented", "predictive_model": "research_model_available" if ready else "training_or_validation_pending",
            "active_models": active, "decision": "AI_MODEL_REQUIRED", "live_execution": False,
            "note": "Only artifacts that passed the walk-forward quality gate are eligible for signal decisions."}


def _normalize_provider_mode(provider: str = "auto", providers: str | None = None) -> str:
    mode = str(providers or provider or "auto").strip().lower()
    if mode not in ("auto", "binance", "nobitex"):
        raise HTTPException(status_code=400, detail="Provider must be auto, binance, or nobitex")
    return mode


async def _get_market_data(
    symbol: str, timeframe: str, limit: int, provider_mode: str = "auto"
):
    symbol = symbol.upper()
    if not SYMBOL_RE.fullmatch(symbol) or symbol not in ACTIVE_SYMBOLS:
        raise HTTPException(status_code=400, detail="Unsupported asset. Active assets: BTCUSDT, DOGEUSDT, ZECUSDT, PEPEUSDT")
    if timeframe not in TIMEFRAMES:
        raise HTTPException(status_code=400, detail=f"Unsupported timeframe. Use: {', '.join(TIMEFRAMES)}")
    mode = _normalize_provider_mode(provider_mode)
    if mode == "binance":
        try:
            candles = await _binance(symbol, TIMEFRAMES[timeframe], limit)
            return symbol, candles, "binance", None
        except Exception as exc:
            raise HTTPException(status_code=502, detail={
                "message": "Selected Binance provider is unavailable or returned invalid candles.",
                "binance_error": f"{type(exc).__name__}: {str(exc)[:240]}",
            }) from exc
    if mode == "nobitex":
        try:
            candles = await _nobitex(symbol, timeframe, limit)
            return symbol, candles, "nobitex", None
        except Exception as exc:
            raise HTTPException(status_code=502, detail={
                "message": "Selected Nobitex provider is unavailable or returned invalid candles.",
                "nobitex_error": f"{type(exc).__name__}: {str(exc)[:240]}",
            }) from exc

    try:
        candles = await _binance(symbol, TIMEFRAMES[timeframe], limit)
        return symbol, candles, "binance", None
    except Exception as exc:
        primary_error = f"{type(exc).__name__}: {str(exc)[:240]}"
        try:
            candles = await _nobitex(symbol, timeframe, limit)
            return symbol, candles, "nobitex", primary_error
        except Exception as fallback_exc:
            raise HTTPException(status_code=502, detail={
                "message": "Both market data providers failed validation or were unavailable.",
                "binance_error": primary_error,
                "nobitex_error": f"{type(fallback_exc).__name__}: {str(fallback_exc)[:240]}",
            }) from fallback_exc


@app.get("/v1/market/candles")
async def market_candles(
    symbol: str = Query("BTCUSDT", min_length=5, max_length=20),
    timeframe: str = Query("1h"), limit: int = Query(200, ge=20, le=500),
    provider: str = Query("auto"), providers: str | None = Query(None),
):
    mode = _normalize_provider_mode(provider, providers)
    symbol, candles, provider, primary_error = await _get_market_data(symbol, timeframe, limit, mode)
    return {"symbol": symbol, "timeframe": timeframe, "provider": provider, "fallback_used": provider == "nobitex", "primary_error": primary_error, "count": len(candles), "quality": "validated_ohlcv", "candles": candles, "fetched_at": datetime.now(timezone.utc).isoformat()}


@app.get("/v1/analysis/features")
async def market_features(
    symbol: str = Query("BTCUSDT", min_length=5, max_length=20),
    timeframe: str = Query("1h"), limit: int = Query(200, ge=50, le=500),
    provider: str = Query("auto"), providers: str | None = Query(None),
):
    mode = _normalize_provider_mode(provider, providers)
    symbol, candles, provider, primary_error = await _get_market_data(symbol, timeframe, limit, mode)
    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "provider": provider,
        "fallback_used": provider == "nobitex",
        "primary_error": primary_error,
        "as_of": candles[-1]["timestamp"],
        "features": _features(candles),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/v1/analysis/indicators")
async def indicator_analysis(
    symbol: str = Query("BTCUSDT", min_length=5, max_length=20),
    timeframe: str = Query("15m"),
    limit: int = Query(500, ge=20, le=500),
    provider: str = Query("auto"), providers: str | None = Query(None),
):
    mode = _normalize_provider_mode(provider, providers)
    symbol, candles, provider, primary_error = await _get_market_data(symbol, timeframe, limit, mode)
    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "provider": provider,
        "fallback_used": provider == "nobitex",
        "primary_error": primary_error,
        "as_of": candles[-1]["timestamp"],
        "indicators": calculate_indicators(candles),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/v1/analysis/model")
async def model_analysis(
    symbol: str = Query("BTCUSDT", min_length=5, max_length=20),
    timeframe: str = Query("15m"),
    days: int = Query(520, ge=7, le=520),
    horizon: int = Query(3, ge=1, le=12),
    neutral_threshold: float = Query(0.002, gt=0.0, le=0.05),
    stop_loss_atr: float = Query(1.5, ge=0.5, le=3.0),
    target_atr: float = Query(1.5, ge=0.5, le=3.0),
    regime_filter: bool = Query(True),
    provider: str = Query("auto"), providers: str | None = Query(None),
):
    mode = _normalize_provider_mode(provider, providers)
    symbol = symbol.upper()
    if symbol not in ACTIVE_SYMBOLS or timeframe not in TIMEFRAMES:
        raise HTTPException(status_code=400, detail="Unsupported market or timeframe")
    # Respect Binance's 50,000-candle historical cap. Nobitex history is
    # separately paginated and capped by its provider-specific request budget.
    max_window_days = max(7, int(50_000 * INTERVAL_MS[timeframe] / 86_400_000))
    effective_days = min(days, max_window_days)
    symbol, candles, provider, primary_error = await _get_learning_data(symbol, timeframe, effective_days, mode)
    result = await asyncio.to_thread(
        train_walk_forward, candles, horizon=horizon, neutral_threshold=neutral_threshold,
        symbol=symbol, timeframe=timeframe, provider=provider,
        fee_bps_per_side=5.0, stop_loss_atr=stop_loss_atr, target_atr=target_atr,
        regime_filter=regime_filter,
    )
    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "provider": provider,
        "fallback_used": provider == "nobitex",
        "primary_error": primary_error,
        "requested_days": days,
        "effective_days": effective_days,
        "actual_candle_count": len(candles),
        "actual_window_days": round((candles[-1]["timestamp"] - candles[0]["timestamp"]) / 86_400_000, 2),
        "as_of": candles[-1]["timestamp"],
        "model": result,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }




@app.get("/v1/backtest/compare")
async def historical_backtest(
    symbol: str = Query("BTCUSDT", min_length=5, max_length=20),
    timeframe: str = Query("15m"),
    days: int = Query(90, ge=7, le=180),
    fee_bps: float = Query(5.0, ge=0.0, le=100.0),
    slippage_bps: float | None = Query(None, ge=0.0, le=100.0),
    provider: str = Query("auto"), providers: str | None = Query(None),
):
    mode = _normalize_provider_mode(provider, providers)
    symbol = symbol.upper()
    if not SYMBOL_RE.fullmatch(symbol):
        raise HTTPException(status_code=400, detail="Invalid symbol format")
    if timeframe not in TIMEFRAMES:
        raise HTTPException(status_code=400, detail=f"Unsupported timeframe. Use: {', '.join(TIMEFRAMES)}")
    # Default execution-cost profile: 0.05% fee per side; estimated slippage
    # is 0.03% per side for BTC and 0.05% per side for DOGE, ZEC, and PEPE.
    # An explicit slippage_bps query parameter overrides the asset profile.
    if slippage_bps is None:
        slippage_bps = 3.0 if symbol == "BTCUSDT" else 5.0
    primary_error = None
    nobitex_countback = min(days * 86_400_000 // INTERVAL_MS[timeframe], 20_000)
    if mode == "binance":
        candles = await _binance_history(symbol, timeframe, days)
        provider = "binance"
    elif mode == "nobitex":
        candles = await _nobitex(symbol, timeframe, nobitex_countback)
        provider = "nobitex"
    else:
        try:
            candles = await _binance_history(symbol, timeframe, days)
            provider = "binance"
        except Exception as exc:
            primary_error = f"{type(exc).__name__}: {str(exc)[:240]}"
            try:
                candles = await _nobitex(symbol, timeframe, nobitex_countback)
                provider = "nobitex"
            except Exception as fallback_exc:
                raise HTTPException(status_code=502, detail={
                    "message": "Historical backtest data unavailable from both providers.",
                    "binance_error": primary_error,
                    "nobitex_error": f"{type(fallback_exc).__name__}: {str(fallback_exc)[:240]}",
                }) from fallback_exc
    result = await asyncio.to_thread(compare_strategies, candles, timeframe, fee_bps, slippage_bps)
    return {
        "symbol": symbol, "provider": provider, "fallback_used": provider == "nobitex",
        "primary_error": primary_error, "requested_days": days,
        "actual_candle_count": len(candles),
        "actual_window_days": round((candles[-1]["timestamp"] - candles[0]["timestamp"]) / 86_400_000, 2),
        "cost_profile": {
            "fee_bps_per_side": fee_bps,
            "slippage_bps_per_side": slippage_bps,
            "round_trip_cost_bps": 2.0 * (fee_bps + slippage_bps),
        },
        "backtest": result,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


# Keep the research learner running continuously; refresh models every 15 minutes.
LEARNING_INTERVAL_SECONDS = 15 * 60
_learning_task: asyncio.Task | None = None
_learning_runtime: dict[str, Any] = {
    "enabled": True, "state": "starting", "last_cycle_started": None,
    "last_cycle_completed": None, "last_error": None, "last_results": {},
}


LEARNING_TRAINING_DAYS = 520
# Best-performing horizons found in 180-day OOF tests; every cycle revalidates.
LEARNING_HORIZON_BY_SYMBOL = {
    "BTCUSDT": 6,
    "DOGEUSDT": 6,
    "ZECUSDT": 3,
    "PEPEUSDT": 3,
}


async def _get_learning_data(
    symbol: str, timeframe: str, days: int | None = None, provider_mode: str = "auto"
):
    """Fetch closed historical candles from the requested exchange, or primary/fallback in auto mode."""
    days = LEARNING_TRAINING_DAYS if days is None else max(7, min(int(days), 520))
    mode = _normalize_provider_mode(provider_mode)
    countback = min(days * 86_400_000 // INTERVAL_MS[timeframe], 5_000)

    if mode == "binance":
        return symbol, await _binance_history(symbol, timeframe, days), "binance", None
    if mode == "nobitex":
        return symbol, await _nobitex(symbol, timeframe, countback), "nobitex", None

    try:
        candles = await _binance_history(symbol, timeframe, days)
        return symbol, candles, "binance", None
    except Exception as exc:
        primary_error = f"{type(exc).__name__}: {str(exc)[:240]}"
        try:
            candles = await _nobitex(symbol, timeframe, countback)
            return symbol, candles, "nobitex", primary_error
        except Exception as fallback_exc:
            raise HTTPException(status_code=502, detail={
                "message": "Historical learning data unavailable from Binance and Nobitex.",
                "binance_error": primary_error,
                "nobitex_error": f"{type(fallback_exc).__name__}: {str(fallback_exc)[:240]}",
            }) from fallback_exc


async def _run_learning_cycle(
    symbol: str = "BTCUSDT", timeframe: str = "15m", limit: int = 500,
    provider_mode: str = "auto",
):
    symbol = symbol.upper()
    if symbol not in ACTIVE_SYMBOLS or timeframe not in TIMEFRAMES:
        raise HTTPException(status_code=400, detail="Unsupported learning market or timeframe")
    symbol, candles, provider, primary_error = await _get_learning_data(
        symbol, timeframe, provider_mode=provider_mode
    )
    outcomes = await asyncio.to_thread(
        settle_signal_predictions, symbol, timeframe, candles, provider=provider
    )
    horizon = LEARNING_HORIZON_BY_SYMBOL.get(symbol, 3)
    artifact_path = f"/data/models/candidates/{symbol}_{timeframe}_{provider}_h{horizon}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.joblib"
    result = await asyncio.to_thread(
        train_walk_forward, candles, horizon=horizon, neutral_threshold=0.002,
        artifact_path=artifact_path, symbol=symbol, timeframe=timeframe,
        provider=provider, fee_bps_per_side=5.0,
    )
    saved = record_training_run(symbol, timeframe, provider, len(candles), result)
    saved["primary_error"] = primary_error
    saved["training_window_days_requested"] = LEARNING_TRAINING_DAYS
    saved["training_window_days_actual"] = round(
        (candles[-1]["timestamp"] - candles[0]["timestamp"]) / 86_400_000, 2
    )
    saved["training_horizon_candles"] = horizon
    saved["signal_outcomes_settled_this_cycle"] = outcomes["settled"]
    saved["signal_outcomes_pending"] = outcomes["pending"]

    # Autonomous market scan: record one validated-model prediction per closed candle.
    artifact = _latest_model_artifact(symbol, timeframe, provider)
    if artifact is not None:
        prediction = await asyncio.to_thread(
            predict_from_artifact, candles, str(artifact),
            expected_provider=provider, expected_symbol=symbol, expected_timeframe=timeframe,
        )
        if prediction.get("status") == "loaded_validated_artifact":
            await asyncio.to_thread(
                record_signal_prediction, symbol, timeframe, int(candles[-1]["timestamp"]),
                str(prediction.get("predicted_class", "neutral")),
                float(prediction.get("confidence", 0.0)),
                float(candles[-1]["close"]), int(prediction.get("horizon_candles", horizon)),
                provider=provider,
            )
            saved["automatic_signal_scan"] = {
                "status": "prediction_recorded",
                "predicted_class": prediction.get("predicted_class"),
                "confidence": prediction.get("confidence"),
                "candle_timestamp": int(candles[-1]["timestamp"]),
            }
        else:
            saved["automatic_signal_scan"] = {"status": prediction.get("status", "prediction_unavailable")}
    else:
        saved["automatic_signal_scan"] = {"status": "no_compatible_validated_model"}
    return saved


async def _learning_loop():
    # Train provider-specific candidates in alternating cycles. This keeps both
    # exchanges represented without doubling the workload of every cycle.
    provider_modes = ("binance", "nobitex")
    cycle_index = 0
    while True:
        provider_mode = provider_modes[cycle_index % len(provider_modes)]
        _learning_runtime["state"] = "training"
        _learning_runtime["provider_mode"] = provider_mode
        _learning_runtime["last_cycle_started"] = datetime.now(timezone.utc).isoformat()
        cycle_results = {}
        cycle_errors = {}
        for symbol in ACTIVE_SYMBOLS:
            try:
                cycle_results[symbol] = await _run_learning_cycle(
                    symbol, PRIMARY_TIMEFRAME, provider_mode=provider_mode
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                cycle_errors[symbol] = f"{type(exc).__name__}: {str(exc)[:240]}"
        _learning_runtime["last_results"] = cycle_results
        _learning_runtime["last_error"] = cycle_errors or None
        _learning_runtime["last_cycle_completed"] = datetime.now(timezone.utc).isoformat()
        _learning_runtime["state"] = "waiting_for_next_cycle" if not cycle_errors else "completed_with_errors"
        cycle_index += 1
        await asyncio.sleep(LEARNING_INTERVAL_SECONDS)


@app.on_event("startup")
async def start_learning_loop():
    global _learning_task
    if _learning_task is None or _learning_task.done():
        _learning_task = asyncio.create_task(_learning_loop())


@app.on_event("shutdown")
async def stop_learning_loop():
    global _learning_task
    if _learning_task is not None:
        _learning_task.cancel()
        try:
            await _learning_task
        except asyncio.CancelledError:
            pass
        _learning_task = None


@app.get("/v1/learning/status")
def get_learning_status(limit: int = Query(20, ge=1, le=100)):
    status = learning_status(limit)
    status["continuous_learning"] = {
        **_learning_runtime,
        "interval_seconds": LEARNING_INTERVAL_SECONDS,
        "active_symbols": list(ACTIVE_SYMBOLS),
        "signal_outcomes": signal_learning_summary(),
    }
    return status


@app.post("/v1/learning/train")
async def train_now(
    symbol: str = Query("BTCUSDT", min_length=5, max_length=20),
    timeframe: str = Query("15m"),
    limit: int = Query(500, ge=220, le=500),
    provider: str = Query("auto"), providers: str | None = Query(None),
):
    mode = _normalize_provider_mode(provider, providers)
    normalized = symbol.upper()
    if normalized not in ACTIVE_SYMBOLS:
        raise HTTPException(status_code=400, detail="Unsupported asset. Active assets: BTCUSDT, DOGEUSDT, ZECUSDT, PEPEUSDT")
    if timeframe not in TIMEFRAMES:
        raise HTTPException(status_code=400, detail="Unsupported timeframe")
    return await _run_learning_cycle(normalized, timeframe, limit, mode)


@app.get("/v1/analysis/signal")
async def actionable_signal(
    symbol: str = Query("BTCUSDT", min_length=5, max_length=20),
    timeframe: str = Query("15m"),
    provider: str = Query("auto"), providers: str | None = Query(None),
):
    """Provider-bound validated ML decision with technical confirmation and ATR risk levels."""
    mode = _normalize_provider_mode(provider, providers)
    symbol, candles, provider, primary_error = await _get_market_data(symbol, timeframe, 500, mode)
    ind = calculate_indicators(candles)
    if ind.get("status") != "ready" or ind.get("atr_14") is None:
        return {"symbol": symbol, "decision": "WAIT", "reason": "insufficient_indicator_history",
                "provider": provider, "as_of": candles[-1]["timestamp"],
                "candles": candles, "indicators": ind}
    price = float(candles[-1]["close"])
    atr = float(ind["atr_14"])
    ema = ind["ema"]
    macd = ind["macd"]
    rsi = float(ind["rsi_14"])
    adx = float(ind["adx_14"] or 0.0)
    plus_di = float(ind["plus_di_14"] or 0.0)
    minus_di = float(ind["minus_di_14"] or 0.0)
    score = 0
    reasons = []
    if price > ema["20"] > ema["50"]:
        score += 1; reasons.append("قیمت بالای EMA20 و EMA50")
    elif price < ema["20"] < ema["50"]:
        score -= 1; reasons.append("قیمت زیر EMA20 و EMA50")
    if macd["histogram"] is not None and macd["histogram"] > 0:
        score += 1; reasons.append("هیستوگرام MACD مثبت")
    elif macd["histogram"] is not None and macd["histogram"] < 0:
        score -= 1; reasons.append("هیستوگرام MACD منفی")
    if rsi >= 55:
        score += 1; reasons.append("RSI متمایل به صعود")
    elif rsi <= 45:
        score -= 1; reasons.append("RSI متمایل به نزول")
    if plus_di > minus_di and adx >= 18:
        score += 1; reasons.append("قدرت روند با DI مثبت")
    elif minus_di > plus_di and adx >= 18:
        score -= 1; reasons.append("قدرت روند با DI منفی")
    if ind["donchian_20"]["breakout_up"]:
        score += 1; reasons.append("شکست سقف ۲۰ کندلی")
    elif ind["donchian_20"]["breakout_down"]:
        score -= 1; reasons.append("شکست کف ۲۰ کندلی")
    artifact = _latest_model_artifact(symbol, timeframe, provider)
    ai_prediction = predict_from_artifact(
        candles, str(artifact), expected_provider=provider,
        expected_symbol=symbol, expected_timeframe=timeframe,
    ) if artifact else {
        "status": "no_validated_model_artifact", "decision": "WAIT",
        "confidence": None, "confidence_percent": None, "confidence_tier": "NO_MODEL",
        "probabilities": None,
    }
    # The trained model is the decision-maker. Rule-based score remains an
    # independent context signal and is never misrepresented as probability.
    ai_decision = ai_prediction.get("decision", "WAIT")
    rule_direction = "BUY" if score >= 3 else ("SELL" if score <= -3 else "WAIT")
    decision = ai_decision if ai_decision == rule_direction and ai_decision != "WAIT" else "WAIT"
    if ai_prediction.get("status") == "loaded_validated_artifact":
        await asyncio.to_thread(
            record_signal_prediction, symbol, timeframe, int(candles[-1]["timestamp"]),
            str(ai_prediction.get("predicted_class", "neutral")),
            float(ai_prediction.get("confidence", 0.0)), price,
            int(ai_prediction.get("horizon_candles", 3)), provider=provider,
        )
    side = 1 if decision == "BUY" else (-1 if decision == "SELL" else 0)
    # Levels are ATR-based scenario levels, not guaranteed fills or predictions.
    entry = price
    stop = entry - side * 1.5 * atr if side else None
    target1 = entry + side * 1.5 * atr if side else None
    target2 = entry + side * 3.0 * atr if side else None
    return {
        "symbol": symbol, "timeframe": timeframe, "provider": provider,
        "fallback_used": provider == "nobitex", "as_of": candles[-1]["timestamp"],
        "candles": candles,
        "price": price, "decision": decision,
        "decision_engine": "validated_ml_model_with_rule_confirmation",
        "ai_model": ai_prediction,
        "rule_confirmation": {"decision": rule_direction, "directional_score": score, "score_is_probability": False},
        "score_scale": "-5 تا +5؛ امتیاز هم‌جهتی قواعد، نه احتمال موفقیت",
        "reasons": reasons, "indicators": {
            "rsi_14": rsi, "adx_14": adx, "ema20": ema["20"], "ema50": ema["50"],
            "macd_histogram": macd["histogram"], "atr_14": atr,
            "trend": ind["trend_regime"]
        },
        "levels": {"entry_reference": entry, "stop_loss": stop, "target_1": target1,
                   "target_2": target2, "risk_reward_t1": 1.0 if side else None,
                   "risk_reward_t2": 2.0 if side else None,
                   "method": "ATR 1.5x stop; targets 1.5x and 3x ATR",
                   "status": "scenario_only_not_guaranteed"},
        "execution_cost_estimate": {"fee_percent_per_side": 0.05,
            "slippage_percent_per_side_estimate": 0.03 if symbol == "BTCUSDT" else 0.05},
        "warning": "تصمیم فقط با مدل آموزش‌دیده و عبورکرده از اعتبارسنجی walk-forward و تأیید هم‌جهت قواعد صادر می‌شود؛ در نبود مدل معتبر یا اختلاف جهت، WAIT. احتمال مدل تضمین موفقیت نیست و سفارش واقعی غیرفعال است."
    }
