import numpy as np

from app.ml_engine import _dataset, _oof_trade_metrics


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



def test_oos_execution_fills_gap_through_stop_at_observed_open():
    candles = _flat_candles()
    candles[386]["open"] = 98.5
    candles[386]["high"] = 99.0
    candles[386]["low"] = 98.0
    candles[386]["close"] = 98.5

    metrics = _oof_trade_metrics(
        candles,
        indices=[384],
        probs=np.asarray([[0.05, 0.05, 0.90]]),
        horizon=2,
        fee_bps=5.0,
        slippage_bps=3.0,
        barrier_threshold=0.001,
        stop_loss_atr=1.0,
        target_atr=1.0,
    )

    # Entry is at candle 385 open=100; candle 386 gaps below the 99 stop.
    # A fill at the stop would understate the loss by 50 bps.
    assert metrics["trades"] == 1
    assert np.isclose(metrics["net_total_return"], (98.5 / 100.0 - 1.0) - 0.0016)



def test_dataset_labels_gap_through_stop_as_loss():
    candles = _flat_candles()
    candles[386]["open"] = 98.5
    candles[386]["high"] = 99.0
    candles[386]["low"] = 98.0
    candles[386]["close"] = 98.5

    _, labels, indices, _ = _dataset(
        candles, horizon=2, threshold=0.001,
        stop_loss_atr=1.0, target_atr=1.0,
    )

    assert indices[0] == 384
    assert labels[0] == -1
