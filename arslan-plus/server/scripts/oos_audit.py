from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from app.main import _get_learning_data
from app.ml_engine import train_walk_forward


SYMBOL = os.environ["SYMBOL"].upper()
TIMEFRAME = os.environ.get("TIMEFRAME", "15m")
DAYS = int(os.environ.get("DAYS", "520"))
REGIME_FILTER = os.environ.get("REGIME_FILTER", "false").lower() in ("1", "true", "yes")
HORIZONS = {"BTCUSDT": 6, "DOGEUSDT": 6, "ZECUSDT": 3, "PEPEUSDT": 3}


async def main() -> None:
    symbol, candles, provider, primary_error = await _get_learning_data(
        SYMBOL, TIMEFRAME, DAYS
    )
    if len(candles) < 400:
        raise RuntimeError(
            f"Insufficient historical candles for a meaningful OOS run: {len(candles)}"
        )
    result = train_walk_forward(
        candles,
        horizon=HORIZONS[SYMBOL],
        symbol=symbol,
        fee_bps_per_side=5.0,
        stop_loss_atr=2.0,
        target_atr=1.0,
        regime_filter=REGIME_FILTER,
    )
    if result.get("status") != "evaluated":
        raise RuntimeError(
            f"Model evaluation did not complete: {result.get('status')} "
            f"(samples={result.get('samples')}, classes={result.get('classes')})"
        )
    payload = {
        "symbol": symbol,
        "timeframe": TIMEFRAME,
        "requested_days": DAYS,
        "actual_candles": len(candles),
        "first_candle_timestamp": candles[0]["timestamp"] if candles else None,
        "last_candle_timestamp": candles[-1]["timestamp"] if candles else None,
        "provider": provider,
        "primary_error": primary_error,
        "horizon": HORIZONS[SYMBOL],
        "costs": {
            "fee_bps_per_side": 5.0,
            "slippage_bps_per_side": 3.0 if symbol == "BTCUSDT" else 5.0,
            "stop_loss_atr": 2.0,
            "target_atr": 1.0,
        },
        "result": result,
    }
    output = Path(f"oos-{symbol}.json")
    output.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    gate = result.get("model_gate", {})
    print(json.dumps({
        "symbol": symbol,
        "provider": provider,
        "candles": len(candles),
        "status": result.get("status"),
        "selected_model": result.get("selected_model"),
        "decision": result.get("decision"),
        "gate": gate,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    asyncio.run(main())
