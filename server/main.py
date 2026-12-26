import time
import requests

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="ARSALAN AI",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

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

session = requests.Session()
session.headers.update({
    "User-Agent": "ARSALAN-AI/1.0"
})

last_provider = None


@app.get("/")
def root():
    return {
        "system": "ARSALAN AI",
        "status": "online",
        "version": "1.0.0"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "timestamp": int(time.time())
    }


def get_binance_price(symbol):
    response = session.get(
        "https://api.binance.com/api/v3/ticker/price",
        params={"symbol": symbol},
        timeout=10
    )

    response.raise_for_status()

    price = float(response.json()["price"])

    if price <= 0:
        raise ValueError("Invalid Binance price")

    return price


def get_nobitex_price(symbol):
    response = session.get(
        f"https://api.nobitex.ir/v2/orderbook/{symbol}",
        timeout=10
    )

    response.raise_for_status()

    data = response.json()

    bids = data.get("bids", [])
    asks = data.get("asks", [])

    if not bids or not asks:
        raise ValueError("Orderbook unavailable")

    bid = float(bids[0][0])
    ask = float(asks[0][0])

    if bid <= 0 or ask <= 0:
        raise ValueError("Invalid Nobitex price")

    return (bid + ask) / 2


@app.get("/v1/assets")
def get_assets():
    return {
        "assets": list(ASSETS.keys()),
        "timeframes": [
            "5m",
            "15m",
            "1h",
            "4h",
            "1d",
            "1w"
        ]
    }


@app.get("/v1/providers")
def get_providers():
    return {
        "primary": "Binance",
        "backup": "Nobitex",
        "last_provider": last_provider
    }


@app.get("/v1/market/{asset}")
def get_market(asset: str):
    global last_provider

    asset = asset.upper()

    if asset not in ASSETS:
        raise HTTPException(
            status_code=404,
            detail="Unsupported asset"
        )

    symbols = ASSETS[asset]

    try:
        price = get_binance_price(symbols["binance"])
        last_provider = "Binance"

        return {
            "system": "ARSALAN AI",
            "asset": asset,
            "price": price,
            "currency": "USDT",
            "provider": "Binance",
            "fallback": False,
            "timestamp": int(time.time())
        }

    except requests.RequestException:
        pass
    except (ValueError, KeyError, TypeError):
        pass

    try:
        price = get_nobitex_price(symbols["nobitex"])
        last_provider = "Nobitex"

        return {
            "system": "ARSALAN AI",
            "asset": asset,
            "price": price,
            "currency": "IRT",
            "provider": "Nobitex",
            "fallback": True,
            "timestamp": int(time.time())
        }

    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=f"Market data unavailable: {error}"
        )
