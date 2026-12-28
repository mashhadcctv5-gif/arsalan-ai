import numpy as np

from app.ml_engine import _dataset


def _flat_candles(count=410):
    return [
        {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 1000.0}
        for _ in range(count)
    ]


def test_dataset_uses_configured_asymmetric_stop_loss():
    candles = _flat_candles()
    candles[385]["low"] = 98.8

    _, labels, indices, _ = _dataset(
        candles, horizon=1, threshold=0.001,
        stop_loss_atr=1.0, target_atr=2.0,
    )

    assert indices[0] == 384
    assert labels[0] == -1


def test_dataset_uses_configured_asymmetric_take_profit():
    candles = _flat_candles()
    candles[385]["high"] = 101.2

    _, labels, indices, _ = _dataset(
        candles, horizon=1, threshold=0.001,
        stop_loss_atr=2.0, target_atr=1.0,
    )

    assert indices[0] == 384
    assert labels[0] == 1


def test_dataset_treats_same_candle_barrier_collision_as_stop_loss():
    candles = _flat_candles()
    candles[385]["high"] = 101.2
    candles[385]["low"] = 98.8

    _, labels, indices, _ = _dataset(
        candles, horizon=1, threshold=0.001,
        stop_loss_atr=1.0, target_atr=1.0,
    )

    assert indices[0] == 384
    # The execution simulator resolves an ambiguous bar conservatively as a stop.
    assert labels[0] == -1
