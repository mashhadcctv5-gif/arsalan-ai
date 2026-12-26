import time
import logging
import threading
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
NOBITEX_URL = "https://api.nobitex.ir"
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

def get_nobitex_price(symbol):
    response = session.get(
        f"{NOBITEX_URL}/v2/orderbook/{symbol}",
        timeout=TIMEOUT,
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
        raise ValueError("Invalid Nobitex orderbook")

    return (bid + ask) / 2


# ==========================================
# UNIFIED MARKET DATA ENGINE
# ==========================================

def get_market_data(asset):
    symbols = ASSETS[asset]

    try:
        price = get_binance_price(symbols["binance"])
        update_state("Binance")
        return {
            "asset": asset,
            "price": price,
            "currency": "USDT",
            "provider": "Binance",
            "fallback": False,
            "timestamp": int(time.time()),
        }
    except Exception as error:
        logger.warning("Binance live price unavailable: %s", error)
        with state_lock:
            system_state["binance_available"] = False
            system_state["last_error"] = str(error)

    try:
        price = get_nobitex_price(symbols["nobitex"])
        update_state("Nobitex")
        return {
            "asset": asset,
            "price": price,
            "currency": "IRT",
            "provider": "Nobitex",
            "fallback": True,
            "timestamp": int(time.time()),
        }
    except Exception as error:
        logger.error("All live market providers failed: %s", error)
        with state_lock:
            system_state["nobitex_available"] = False
            system_state["last_error"] = str(error)
        raise HTTPException(status_code=503, detail="All live market data providers unavailable")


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
        targets = [price + atr * 2, price + atr * 3, price + atr * 4]
    elif signal == "SHORT":
        stop_loss = price + (atr * 1.5)
        targets = [price - atr * 2, price - atr * 3, price - atr * 4]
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

def analyze_market(asset, timeframe):
    symbol = ASSETS[asset]["binance"]

    try:
        base_frame = get_binance_klines(symbol, timeframe)
        indicators = calculate_indicators(base_frame)
        base_decision = generate_signal(indicators)

        timeframe_context = []
        for higher_timeframe in HIGHER_TIMEFRAMES[timeframe]:
            higher_frame = get_binance_klines(symbol, higher_timeframe)
            higher_indicators = calculate_indicators(higher_frame)
            higher_decision = generate_signal(higher_indicators)
            timeframe_context.append({
                "timeframe": higher_timeframe,
                "decision": higher_decision,
                "price": higher_indicators["price"],
            })

        decision = combine_timeframe_signals(base_decision, timeframe_context)

        # ML uses a longer, closed-candle history and a chronological holdout.
        ml_frame = get_binance_klines(symbol, timeframe, limit=1000)
        ml_result = analyze_with_ml(asset, timeframe, ml_frame)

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

        risk = calculate_risk(indicators, decision["signal"])

        with state_lock:
            system_state["binance_available"] = True
            system_state["last_provider"] = "Binance"
            system_state["last_success"] = int(time.time())
            system_state["last_error"] = None

        return {
            "system": "ARSALAN AI",
            "version": VERSION,
            "asset": asset,
            "timeframe": timeframe,
            "provider": "Binance",
            "timestamp": int(time.time()),
            "market": {"price": indicators["price"], "currency": "USDT"},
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
            "provider_note": "Historical analysis currently requires Binance candles; Nobitex is used as live-price backup only.",
            "ml_note": "Three classifiers use a chronological holdout; vote agreement is not a win probability.",
        }

    except Exception as error:
        logger.exception("Analysis failed for %s %s", asset, timeframe)
        with state_lock:
            system_state["last_error"] = str(error)
        raise HTTPException(
            status_code=503,
            detail="Technical analysis unavailable. Valid closed Binance candles are required for all checked timeframes.",
        )


# ==========================================
# API ROUTES
# ==========================================


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    return """
<!doctype html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ARSALAN AI | داشبورد</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0b1220;color:#e5edf8;font-family:Tahoma,Arial,sans-serif}
main{max-width:1100px;margin:auto;padding:22px}header{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
h1{font-size:23px;margin:4px 0}.muted{color:#91a2ba;font-size:13px}
select,button{background:#172338;color:#e5edf8;border:1px solid #30425d;border-radius:9px;padding:10px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin-top:18px}
.card{background:#111d30;border:1px solid #263852;border-radius:14px;padding:15px}
.signal{font-size:23px;font-weight:bold;margin:10px 0}.LONG{color:#36d399}.SHORT{color:#fb7185}.WAIT{color:#fbbf24}
.meta{display:flex;justify-content:space-between;margin-top:9px;color:#a8b7cc;font-size:13px}
#chartSignals{margin-top:22px}.empty{padding:18px;text-align:center;color:#91a2ba}
table{width:100%;border-collapse:collapse}td,th{padding:12px;border-bottom:1px solid #263852;text-align:right;font-size:13px}
.badge{border-radius:20px;padding:5px 9px;background:#1d2b42}
</style></head>
<body><main>
<header><div><h1>ARSALAN AI</h1><div class="muted">پنل سیگنال‌ها · نمایش سیگنال‌های قوی روی چارت در مرحله بعد</div></div>
<div><select id="tf"><option>5m</option><option>15m</option><option selected>1h</option><option>4h</option><option>1d</option><option>1w</option></select> <button onclick="loadSignals()">به‌روزرسانی</button></div></header>
<section class="grid" id="cards"><div class="card empty">در حال دریافت سیگنال‌ها...</div></section>
<section class="card" id="chartSignals"><h3>سیگنال‌های قابل مشاهده</h3><div class="muted">همه سیگنال‌ها اینجا فهرست می‌شوند؛ فعلاً هیچ درصد احتمال برد تأییدنشده‌ای نمایش داده نمی‌شود.</div><div id="rows" class="empty">در انتظار داده</div></section>
<div class="muted" style="margin-top:16px" id="updated"></div>
</main><script>
async function loadSignals(){
 const cards=document.getElementById('cards'),rows=document.getElementById('rows');
 cards.innerHTML='<div class="card empty">در حال دریافت...</div>';
 try{
  const tf=document.getElementById('tf').value;
  const r=await fetch('/v1/signals?timeframe='+encodeURIComponent(tf));
  if(!r.ok)throw new Error('HTTP '+r.status);
  const data=await r.json(); const list=data.signals||[];
  cards.innerHTML=list.map(x=>{
   const d=x.decision||{},sig=d.signal||'UNAVAILABLE';
   const cls=['LONG','SHORT','WAIT'].includes(sig)?sig:'WAIT';
   return '<article class="card"><div class="meta"><span>'+x.asset+'</span><span class="badge">'+tf+'</span></div><div class="signal '+cls+'">'+sig+'</div><div class="meta"><span>قیمت</span><b>'+ (x.price==null?'—':Number(x.price).toLocaleString())+'</b></div><div class="meta"><span>امتیاز</span><b>'+ (d.score??'—')+'</b></div><div class="meta"><span>توافق تایم‌فریم</span><b>'+ (d.higher_timeframe_agreement==null?'نامشخص':Math.round(d.higher_timeframe_agreement*100)+'٪')+'</b></div><div class="meta"><span>مبنای تصمیم</span><b>'+ (d.decision_basis||'تحلیل تکنیکال')+'</b></div></article>';
  }).join('')||'<div class="card empty">سیگنالی موجود نیست</div>';
  rows.innerHTML='<table><thead><tr><th>دارایی</th><th>سیگنال</th><th>قیمت</th><th>وضعیت</th></tr></thead><tbody>'+list.map(x=>'<tr><td>'+x.asset+'</td><td class="'+((x.decision||{}).signal||'WAIT')+'">'+((x.decision||{}).signal||'—')+'</td><td>'+(x.price==null?'—':Number(x.price).toLocaleString())+'</td><td>'+(x.status||'—')+'</td></tr>').join('')+'</tbody></table>';
  document.getElementById('updated').textContent='آخرین به‌روزرسانی: '+new Date().toLocaleString('fa-IR');
 }catch(e){cards.innerHTML='<div class="card empty">خطا در دریافت سیگنال‌ها: '+e.message+'</div>';rows.textContent='سرویس سیگنال در دسترس نیست.'}
}
loadSignals();setInterval(loadSignals,60000);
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
    return {
        "primary": "Binance",
        "backup": "Nobitex",
        "automatic_fallback": True,
        "fallback_scope": "live_price_only",
        "historical_analysis_provider": "Binance",
        "state": state,
    }


@app.get("/v1/market/{asset}")
def market(asset: str):
    asset = asset.upper()
    if asset not in ASSETS:
        raise HTTPException(status_code=404, detail="Unsupported asset")
    return {"system": "ARSALAN AI", **get_market_data(asset)}


@app.get("/v1/analysis/{asset}")
def analysis(asset: str, timeframe: str = Query(default="1h")):
    asset = asset.upper()
    if asset not in ASSETS:
        raise HTTPException(status_code=404, detail="Unsupported asset")
    if timeframe not in TIMEFRAMES:
        raise HTTPException(status_code=400, detail="Unsupported timeframe")
    return analyze_market(asset, timeframe)


@app.get("/v1/ml/{asset}")
def ml_analysis(asset: str, timeframe: str = Query(default="1h"), refresh: bool = Query(default=False)):
    asset = asset.upper()
    if asset not in ASSETS:
        raise HTTPException(status_code=404, detail="Unsupported asset")
    if timeframe not in TIMEFRAMES:
        raise HTTPException(status_code=400, detail="Unsupported timeframe")
    try:
        frame = get_binance_klines(ASSETS[asset]["binance"], timeframe, limit=1000)
        return {
            "system": "ARSALAN AI",
            "version": VERSION,
            "asset": asset,
            "timeframe": timeframe,
            "provider": "Binance",
            "ml_analysis": analyze_with_ml(asset, timeframe, frame, force_refresh=refresh),
        }
    except Exception as error:
        logger.exception("ML analysis failed for %s %s", asset, timeframe)
        raise HTTPException(status_code=503, detail="ML analysis unavailable")

@app.get("/v1/signals")
def signals(timeframe: str = Query(default="1h")):
    if timeframe not in TIMEFRAMES:
        raise HTTPException(status_code=400, detail="Unsupported timeframe")

    results = []
    for asset in ASSETS:
        try:
            result = analyze_market(asset, timeframe)
            results.append({
                "asset": asset,
                "timeframe": timeframe,
                "decision": result["decision"],
                "price": result["market"]["price"],
                "provider": result["provider"],
                "status": "available",
            })
        except HTTPException as error:
            results.append({
                "asset": asset,
                "timeframe": timeframe,
                "status": "unavailable",
                "error": error.detail,
            })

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
        "primary_provider": "Binance",
        "backup_provider": "Nobitex",
        "fallback_scope": "live_price_only",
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
