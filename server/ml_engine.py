import hashlib
import threading
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import accuracy_score, balanced_accuracy_score

MIN_CANDLES = 400
FORWARD_HORIZON = 3
ATR_THRESHOLD = 0.6
CACHE_TTL_SECONDS = 900
MAX_CACHE_ENTRIES = 64
FEE_BPS_PER_SIDE = 5
SLIPPAGE_BPS_PER_SIDE = 5
MIN_OOS_TRADES = 30
MIN_NET_WIN_RATE = 0.51

_cache = {}
_cache_lock = threading.Lock()

FEATURE_COLUMNS = [
    "return_1", "return_3", "return_6", "return_12",
    "ema_gap_9_21", "ema_gap_21_50", "ema_gap_50_200",
    "rsi", "macd_atr", "atr_pct", "volume_z",
    "candle_body", "candle_range", "close_position",
]



def _store_cache(cache_key, now, result):
    with _cache_lock:
        expired = [
            key for key, value in _cache.items()
            if now - value["trained_at"] >= CACHE_TTL_SECONDS
        ]
        for key in expired:
            _cache.pop(key, None)
        if cache_key not in _cache and len(_cache) >= MAX_CACHE_ENTRIES:
            oldest = min(_cache, key=lambda key: _cache[key]["trained_at"])
            _cache.pop(oldest, None)
        _cache[cache_key] = {"trained_at": now, "result": result}


def _make_dataset(frame):
    data = frame.copy().reset_index(drop=True)
    close = data["close"].astype(float)
    high = data["high"].astype(float)
    low = data["low"].astype(float)
    volume = data["volume"].astype(float)

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = (100 - 100 / (1 + rs)).fillna(50)
    rsi = rsi.mask((loss == 0) & (gain > 0), 100)
    rsi = rsi.mask((gain == 0) & (loss > 0), 0)

    previous_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = true_range.ewm(alpha=1 / 14, adjust=False).mean()

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_signal = macd.ewm(span=9, adjust=False).mean()

    volume_mean = volume.rolling(30).mean()
    volume_std = volume.rolling(30).std().replace(0, np.nan)
    candle_range = (high - low).replace(0, np.nan)

    features = pd.DataFrame({
        "return_1": close.pct_change(1),
        "return_3": close.pct_change(3),
        "return_6": close.pct_change(6),
        "return_12": close.pct_change(12),
        "ema_gap_9_21": (ema9 - ema21) / close,
        "ema_gap_21_50": (ema21 - ema50) / close,
        "ema_gap_50_200": (ema50 - ema200) / close,
        "rsi": rsi / 100.0,
        "macd_atr": (macd - macd_signal) / atr.replace(0, np.nan),
        "atr_pct": atr / close,
        "volume_z": (volume - volume_mean) / volume_std,
        "candle_body": (close - data["open"].astype(float)) / candle_range,
        "candle_range": (high - low) / close,
        "close_position": (close - low) / candle_range,
    })

    future_return = close.shift(-FORWARD_HORIZON) - close
    normalized_move = future_return / atr.replace(0, np.nan)
    labels = pd.Series(
        np.select(
            [normalized_move > ATR_THRESHOLD, normalized_move < -ATR_THRESHOLD],
            [1, -1],
            default=0,
        ),
        index=data.index,
        dtype="int64",
    )

    dataset = features.replace([np.inf, -np.inf], np.nan).dropna()
    dataset = dataset.iloc[:-FORWARD_HORIZON]
    labels = labels.loc[dataset.index]
    return dataset, labels, features.replace([np.inf, -np.inf], np.nan)


def _models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=220, max_depth=9, min_samples_leaf=4,
            class_weight="balanced", random_state=42, n_jobs=1,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=220, max_depth=9, min_samples_leaf=4,
            class_weight="balanced", random_state=42, n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=120, max_leaf_nodes=15, l2_regularization=1.0,
            learning_rate=0.08, random_state=42,
        ),
    }


def analyze_with_ml(asset, timeframe, frame, force_refresh=False, provider="unknown"):
    # Reuse an ML result only for the same provider and exact OHLCV input.
    identity_columns = [column for column in ("open_time", "close_time", "open", "high", "low", "close", "volume") if column in frame.columns]
    if not {"open", "high", "low", "close", "volume"}.issubset(identity_columns):
        return {"status": "invalid_market_data", "signal": "WAIT", "reason": "Required OHLCV columns are missing."}
    fingerprint = hashlib.sha256(
        pd.util.hash_pandas_object(frame[identity_columns], index=False).values.tobytes()
    ).hexdigest()
    cache_key = (asset, timeframe, provider, fingerprint)
    now = time.time()
    with _cache_lock:
        cached = _cache.get(cache_key)
        if cached and not force_refresh and now - cached["trained_at"] < CACHE_TTL_SECONDS:
            result = dict(cached["result"])
            result["cache"] = "hit"
            return result

    if len(frame) < MIN_CANDLES:
        return {
            "status": "insufficient_data",
            "signal": "WAIT",
            "reason": f"At least {MIN_CANDLES} closed candles are required.",
            "candles_received": len(frame),
        }

    try:
        x, y, latest_features = _make_dataset(frame)
        if len(x) < 300 or y.nunique() < 2:
            return {
                "status": "insufficient_training_samples",
                "signal": "WAIT",
                "reason": "Not enough valid labeled samples or class diversity.",
                "training_samples": len(x),
            }

        split = int(len(x) * 0.8)
        # Purge the final training rows: their forward labels overlap the
        # beginning of validation and would otherwise leak future outcomes.
        purge_gap = FORWARD_HORIZON
        train_end = max(0, split - purge_gap)
        x_train, x_valid = x.iloc[:train_end], x.iloc[split:]
        y_train, y_valid = y.iloc[:train_end], y.iloc[split:]
        if y_train.nunique() < 2 or len(x_train) < 200 or len(x_valid) < 30:
            return {
                "status": "insufficient_validation_data",
                "signal": "WAIT",
                "reason": "Purged chronological validation split is not reliable.",
                "training_samples": len(x_train),
                "validation_samples": len(x_valid),
                "purged_samples": purge_gap,
            }

        fitted = {}
        metrics = {}
        validation_predictions = {}
        latest_row = latest_features[FEATURE_COLUMNS].dropna().tail(1)
        if latest_row.empty:
            return {"status": "invalid_latest_features", "signal": "WAIT"}

        for name, model in _models().items():
            model.fit(x_train, y_train)
            valid_prediction = model.predict(x_valid)
            validation_predictions[name] = valid_prediction
            directional_predictions = valid_prediction != 0
            directional_count = int(directional_predictions.sum())
            directional_precision = (
                float(np.mean(y_valid.to_numpy()[directional_predictions] == valid_prediction[directional_predictions]))
                if directional_count else 0.0
            )
            metrics[name] = {
                "accuracy": round(float(accuracy_score(y_valid, valid_prediction)), 4),
                "balanced_accuracy": round(float(balanced_accuracy_score(y_valid, valid_prediction)), 4),
                "directional_precision": round(directional_precision, 4),
                "directional_coverage": round(float(directional_predictions.mean()), 4),
                "directional_predictions": directional_count,
            }
            model.fit(x, y)
            fitted[name] = int(model.predict(latest_row[FEATURE_COLUMNS])[0])

        # Require a 2-of-3 directional majority; a single model cannot
        # create a directional prediction by itself.
        votes = list(fitted.values())
        positive_votes = sum(1 for value in votes if value == 1)
        negative_votes = sum(1 for value in votes if value == -1)
        signal = "LONG" if positive_votes >= 2 else "SHORT" if negative_votes >= 2 else "WAIT"
        matching_votes = (
            sum(1 for value in votes if value == (1 if signal == "LONG" else -1))
            if signal != "WAIT" else 0
        )
        vote_strength = round(matching_votes / len(votes), 2)

        # Strict chronological, non-overlapping OOS simulation. The signal is
        # known at candle close; entry is next candle open and exit is the
        # configured horizon candle close. Costs are charged on both sides.
        validation_vote_matrix = np.vstack(list(validation_predictions.values()))
        validation_positive_votes = np.sum(validation_vote_matrix == 1, axis=0)
        validation_negative_votes = np.sum(validation_vote_matrix == -1, axis=0)
        validation_ensemble = np.where(
            validation_positive_votes >= 2, 1,
            np.where(validation_negative_votes >= 2, -1, 0)
        )
        validation_frame = frame.reset_index(drop=True)
        round_trip_cost = 2 * (FEE_BPS_PER_SIDE + SLIPPAGE_BPS_PER_SIDE) / 10000.0
        oos_trades = []
        next_entry_index = 0

        for row_index, direction in zip(x_valid.index, validation_ensemble):
            direction = int(direction)
            signal_index = int(row_index)
            entry_index = signal_index + 1
            exit_index = signal_index + FORWARD_HORIZON
            if direction == 0 or entry_index < next_entry_index:
                continue
            if exit_index >= len(validation_frame):
                continue

            entry = float(validation_frame.iloc[entry_index]["open"])
            exit_price = float(validation_frame.iloc[exit_index]["close"])
            if not np.isfinite(entry) or not np.isfinite(exit_price) or entry <= 0 or exit_price <= 0:
                continue

            gross_return = (exit_price / entry - 1.0) * direction
            net_return = gross_return - round_trip_cost
            oos_trades.append({
                "signal_index": signal_index,
                "entry_index": entry_index,
                "exit_index": exit_index,
                "side": "LONG" if direction > 0 else "SHORT",
                "entry": entry,
                "exit": exit_price,
                "gross_return_pct": round(gross_return * 100, 4),
                "net_return_pct": round(net_return * 100, 4),
                "result": "WIN" if net_return > 0 else "LOSS",
            })
            next_entry_index = exit_index + 1

        net_returns = np.array([trade["net_return_pct"] / 100 for trade in oos_trades], dtype=float)
        net_wins = int(np.sum(net_returns > 0))
        net_win_rate = (net_wins / len(oos_trades)) if oos_trades else 0.0
        compounded_return = (float(np.prod(1.0 + net_returns)) - 1.0) if oos_trades else 0.0
        oos_backtest = {
            "method": "purged_chronological_holdout_non_overlapping_next_open_to_horizon_close",
            "trades": len(oos_trades),
            "wins": net_wins,
            "losses": len(oos_trades) - net_wins,
            "net_win_rate": round(net_win_rate, 4),
            "total_compounded_net_return_pct": round(compounded_return * 100, 4),
            "fee_bps_per_side": FEE_BPS_PER_SIDE,
            "slippage_bps_per_side": SLIPPAGE_BPS_PER_SIDE,
            "round_trip_cost_pct": round(round_trip_cost * 100, 4),
            "minimum_required_trades": MIN_OOS_TRADES,
            "minimum_net_win_rate": MIN_NET_WIN_RATE,
            "trade_log": oos_trades[-100:],
        }

        if len(oos_trades) < MIN_OOS_TRADES:
            result = {
                "status": "insufficient_oos_trades",
                "signal": "WAIT",
                "reason": "The chronological out-of-sample test has fewer than the required 30 non-overlapping trades.",
                "validation": {
                    "method": "purged_chronological_80_20_holdout",
                    "training_samples": len(x_train),
                    "validation_samples": len(x_valid),
                    "purged_samples": purge_gap,
                    "metrics": metrics,
                    "oos_backtest": oos_backtest,
                },
                "provider": provider,
                "data_fingerprint": fingerprint,
                "cache": "miss",
            }
            _store_cache(cache_key, now, result)
            return result

        if net_win_rate < MIN_NET_WIN_RATE or compounded_return <= 0:
            result = {
                "status": "validation_failed",
                "signal": "WAIT",
                "reason": "Out-of-sample net win rate or compounded net return did not meet the acceptance threshold.",
                "validation": {
                    "method": "purged_chronological_80_20_holdout",
                    "training_samples": len(x_train),
                    "validation_samples": len(x_valid),
                    "purged_samples": purge_gap,
                    "metrics": metrics,
                    "oos_backtest": oos_backtest,
                },
                "provider": provider,
                "data_fingerprint": fingerprint,
                "cache": "miss",
            }
            _store_cache(cache_key, now, result)
            return result

        result = {
            "status": "trained",
            "signal": signal,
            "model_predictions": {
                name: ("LONG" if value == 1 else "SHORT" if value == -1 else "WAIT")
                for name, value in fitted.items()
            },
            "model_agreement": vote_strength,
            "confidence_type": "ensemble_vote_agreement_not_win_probability",
            "validation": {
                "method": "purged_chronological_80_20_holdout",
                "training_samples": len(x_train),
                "validation_samples": len(x_valid),
                "purged_samples": purge_gap,
                "metrics": metrics,
                "oos_backtest": oos_backtest,
            },
            "target_definition": {
                "horizon_candles": FORWARD_HORIZON,
                "threshold_atr": ATR_THRESHOLD,
                "classes": {"-1": "SHORT", "0": "WAIT", "1": "LONG"},
            },
            "trained_at": int(now),
            "provider": provider,
            "data_fingerprint": fingerprint,
            "cache": "miss",
        }
        _store_cache(cache_key, now, result)
        return result

    except Exception as error:
        return {
            "status": "training_error",
            "signal": "WAIT",
            "reason": str(error)[:300],
        }
