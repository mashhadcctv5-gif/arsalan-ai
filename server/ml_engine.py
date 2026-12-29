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

_cache = {}
_cache_lock = threading.Lock()

FEATURE_COLUMNS = [
    "return_1", "return_3", "return_6", "return_12",
    "ema_gap_9_21", "ema_gap_21_50", "ema_gap_50_200",
    "rsi", "macd_atr", "atr_pct", "volume_z",
    "candle_body", "candle_range", "close_position",
]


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
            class_weight="balanced", random_state=42, n_jobs=-1,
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



def _net_oos_backtest(frame, validation_indices, ensemble_predictions):
    """Evaluate purged holdout predictions as non-overlapping trades after costs."""
    fee_per_side_pct = 0.05
    slippage_round_trip_pct = 0.05
    data = frame.reset_index(drop=True)
    close = pd.to_numeric(data["close"], errors="coerce").to_numpy(dtype=float)
    trades = []
    last_exit_index = -1
    for raw_index, prediction in zip(validation_indices, ensemble_predictions):
        index = int(raw_index)
        exit_index = index + FORWARD_HORIZON
        direction = int(prediction)
        if direction == 0 or index < last_exit_index:
            continue
        if index < 0 or exit_index >= len(close):
            continue
        entry_price = close[index]
        exit_price = close[exit_index]
        if not np.isfinite(entry_price) or not np.isfinite(exit_price) or entry_price <= 0:
            continue
        gross_pct = ((exit_price / entry_price) - 1.0) * 100.0 * direction
        net_pct = gross_pct - (2.0 * fee_per_side_pct) - slippage_round_trip_pct
        if not np.isfinite(net_pct):
            continue
        trades.append(net_pct)
        last_exit_index = exit_index
    count = len(trades)
    win_rate = float(sum(value > 0 for value in trades) / count) if count else 0.0
    net_return = float((np.prod([1.0 + value / 100.0 for value in trades]) - 1.0) * 100.0) if count else 0.0
    gross_return = float((np.prod([1.0 + (value + 2.0 * fee_per_side_pct + slippage_round_trip_pct) / 100.0 for value in trades]) - 1.0) * 100.0) if count else 0.0
    passed = count >= 30 and win_rate >= 0.51 and net_return > 0.0
    return {
        "status": "passed" if passed else "failed",
        "method": "purged_chronological_holdout_non_overlapping_fixed_horizon",
        "non_overlapping_trades": count,
        "net_win_rate": round(win_rate, 4),
        "net_return_pct": round(net_return, 4),
        "gross_return_pct": round(gross_return, 4),
        "fee_per_side_pct": fee_per_side_pct,
        "slippage_round_trip_pct": slippage_round_trip_pct,
        "round_trip_cost_pct": round(2.0 * fee_per_side_pct + slippage_round_trip_pct, 4),
        "forward_horizon_candles": FORWARD_HORIZON,
    }

def analyze_with_ml(asset, timeframe, frame, force_refresh=False):
    cache_key = (asset, timeframe)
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

        prediction_matrix = np.vstack([validation_predictions[name] for name in validation_predictions])
        ensemble_validation = []
        for row in prediction_matrix.T:
            vote = int(np.sum(row))
            ensemble_validation.append(1 if vote > 0 else -1 if vote < 0 else 0)
        net_backtest = _net_oos_backtest(frame, x_valid.index.to_numpy(), ensemble_validation)

        votes = list(fitted.values())
        vote_sum = sum(votes)
        if vote_sum > 0:
            signal = "LONG"
        elif vote_sum < 0:
            signal = "SHORT"
        else:
            signal = "WAIT"

        matching_votes = sum(1 for value in votes if value == (1 if signal == "LONG" else -1)) if signal != "WAIT" else votes.count(0)
        vote_strength = round(matching_votes / len(votes), 2)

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
                "backtest": net_backtest,
            },
            "target_definition": {
                "horizon_candles": FORWARD_HORIZON,
                "threshold_atr": ATR_THRESHOLD,
                "classes": {"-1": "SHORT", "0": "WAIT", "1": "LONG"},
            },
            "trained_at": int(now),
            "cache": "miss",
        }
        with _cache_lock:
            _cache[cache_key] = {"trained_at": now, "result": result}
        return result

    except Exception as error:
        return {
            "status": "training_error",
            "signal": "WAIT",
            "reason": str(error)[:300],
        }
