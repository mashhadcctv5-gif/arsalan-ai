from __future__ import annotations

from typing import Any
from pathlib import Path
import hashlib
import re

import joblib

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


REGIME_NAMES = ("bull_trend", "bear_trend", "range", "high_volatility", "transition")
FEATURE_NAMES = (
    "return_1", "return_3", "return_6", "range_pct", "body_pct",
    "ema_gap_12_26", "ema_gap_20_50", "rsi_14", "volatility_14",
    "volume_ratio_20", "close_location", "momentum_12",
    "regime_bull_trend", "regime_bear_trend", "regime_range",
    "regime_high_volatility", "regime_transition",
    "return_24", "return_48", "atr_pct_14", "ema20_slope_5", "ema50_slope_10",
    "distance_high_20", "distance_low_20", "volume_zscore_20",
    "upper_wick_pct", "lower_wick_pct", "realized_vol_48",
)
CLASS_NAMES = {-1: "down", 0: "neutral", 1: "up"}
ENTRY_CONFIDENCE_THRESHOLD = 0.55
BOLD_CONFIDENCE_THRESHOLD = 0.80


def _ema_last(values: np.ndarray, period: int) -> float:
    """Return the latest EMA using an SMA seed and standard EMA recursion."""
    if len(values) < period:
        return float(np.mean(values))
    current = float(np.mean(values[:period]))
    alpha = 2.0 / (period + 1)
    for value in values[period:]:
        current = alpha * float(value) + (1.0 - alpha) * current
    return current


def _regime_at(close: np.ndarray, index: int) -> str:
    """Causal regime tag: uses only candles at or before index."""
    current_vol = float(np.std(np.diff(np.log(close[index-14:index+1]))))
    historical_vols = []
    start = max(50, index - 100)
    for j in range(start, index + 1):
        if j >= 14:
            historical_vols.append(float(np.std(np.diff(np.log(close[j-14:j+1])))))
    baseline = float(np.median(historical_vols)) if historical_vols else current_vol
    if baseline > 0 and current_vol > baseline * 1.5:
        return "high_volatility"
    ema20 = _ema_last(close[:index+1], 20)
    ema50 = _ema_last(close[:index+1], 50)
    gap = (ema20 - ema50) / close[index]
    momentum = close[index] / close[index-12] - 1.0
    if gap > 0.0015 and momentum > 0:
        return "bull_trend"
    if gap < -0.0015 and momentum < 0:
        return "bear_trend"
    if abs(gap) <= 0.0015 and abs(momentum) <= 0.01:
        return "range"
    return "transition"



def _ema_series(values: np.ndarray, period: int) -> np.ndarray:
    out = np.empty(len(values), dtype=float)
    seed = float(np.mean(values[:period]))
    out[:period] = seed
    alpha = 2.0 / (period + 1)
    current = seed
    for i in range(period, len(values)):
        current = alpha * float(values[i]) + (1.0-alpha) * current
        out[i] = current
    return out


def _regime_series(close: np.ndarray) -> list[str]:
    """Precompute causal regimes for longer training windows."""
    n = len(close)
    log_returns = np.diff(np.log(close))
    volatility = np.zeros(n, dtype=float)
    for i in range(14, n):
        volatility[i] = float(np.std(log_returns[i-14:i]))
    ema20 = _ema_series(close, 20)
    ema50 = _ema_series(close, 50)
    result = []
    for i in range(n):
        if i < 50:
            result.append("transition")
            continue
        baseline = float(np.median(volatility[max(50, i-100):i+1]))
        if baseline > 0 and volatility[i] > baseline * 1.5:
            result.append("high_volatility")
            continue
        gap = (ema20[i]-ema50[i])/close[i]
        momentum = close[i]/close[i-12]-1.0
        if gap > 0.0015 and momentum > 0:
            result.append("bull_trend")
        elif gap < -0.0015 and momentum < 0:
            result.append("bear_trend")
        elif abs(gap) <= 0.0015 and abs(momentum) <= 0.01:
            result.append("range")
        else:
            result.append("transition")
    return result


def _regime_vector(regime: str) -> list[float]:
    return [1.0 if regime == name else 0.0 for name in REGIME_NAMES]


def _dataset(candles: list[dict[str, Any]], horizon: int, threshold: float):
    close = np.asarray([float(c["close"]) for c in candles], dtype=float)
    high = np.asarray([float(c["high"]) for c in candles], dtype=float)
    low = np.asarray([float(c["low"]) for c in candles], dtype=float)
    opn = np.asarray([float(c["open"]) for c in candles], dtype=float)
    volume = np.asarray([float(c["volume"]) for c in candles], dtype=float)
    rows, labels, indices = [], [], []
    regimes = _regime_series(close)
    ema12_series, ema26_series = _ema_series(close, 12), _ema_series(close, 26)
    ema20_series, ema50_series = _ema_series(close, 20), _ema_series(close, 50)

    # Every feature at t uses data no later than t. The label uses t+horizon.
    for i in range(50, len(close) - horizon):
        def ret(k: int) -> float:
            return close[i] / close[i-k] - 1.0

        ema12, ema26 = ema12_series[i], ema26_series[i]
        ema20, ema50 = ema20_series[i], ema50_series[i]
        changes = np.diff(close[i-14:i+1])
        gains = np.maximum(changes, 0).mean()
        losses = np.maximum(-changes, 0).mean()
        rsi = 100.0 if losses == 0 and gains > 0 else (50.0 if losses == 0 else 100.0 - 100.0/(1.0+gains/losses))
        vol_window = volume[i-19:i+1]
        vol_mean = float(vol_window.mean())
        tr = np.maximum(high[i-13:i+1] - low[i-13:i+1],
                        np.maximum(np.abs(high[i-13:i+1] - close[i-14:i]),
                                   np.abs(low[i-13:i+1] - close[i-14:i])))
        atr = float(np.mean(tr))
        regime = regimes[i]
        rows.append([
            ret(1), ret(3), ret(6), (high[i]-low[i])/close[i],
            (close[i]-opn[i])/close[i],
            (ema12-ema26)/close[i], (ema20-ema50)/close[i],
            rsi, float(np.std(np.diff(np.log(close[i-14:i+1])))),
            float(volume[i]/vol_mean) if vol_mean > 0 else 0.0,
            (close[i]-low[i])/(high[i]-low[i]) if high[i] > low[i] else 0.5,
            ret(12), *_regime_vector(regime),
            ret(24), ret(48), atr/close[i],
            float(ema20_series[i]/ema20_series[i-5]-1.0),
            float(ema50_series[i]/ema50_series[i-10]-1.0),
            float(close[i]/np.max(high[i-19:i+1])-1.0),
            float(close[i]/np.min(low[i-19:i+1])-1.0),
            float((volume[i]-vol_mean)/(np.std(vol_window)+1e-12)),
            float((high[i]-max(opn[i],close[i]))/close[i]),
            float((min(opn[i],close[i])-low[i])/close[i]),
            float(np.std(np.diff(np.log(close[i-48:i+1])))),
        ])
        # Match the executable OOF trade: enter at the next candle open,
        # size barriers from ATR known at t, and inspect the next horizon candles.
        entry = float(opn[i + 1])
        barrier = max(1.5 * atr, entry * threshold)
        upper, lower = entry + barrier, entry - barrier
        outcome = 0
        for j in range(i + 1, i + horizon + 1):
            hit_up, hit_down = high[j] >= upper, low[j] <= lower
            if hit_up and hit_down:
                outcome = 0
                break
            if hit_up:
                outcome = 1
                break
            if hit_down:
                outcome = -1
                break
        else:
            expiry_return = close[i+horizon] / entry - 1.0
            outcome = 1 if expiry_return > threshold else (-1 if expiry_return < -threshold else 0)
        labels.append(outcome)
        indices.append(i)

    return np.asarray(rows, dtype=float), np.asarray(labels, dtype=int), indices, regimes


class RegimeAdaptiveRuleClassifier:
    """Causal, deterministic trend/range rule used as a benchmark candidate."""
    def fit(self, X, y):
        self.classes_ = np.asarray([-1, 0, 1], dtype=int)
        return self

    def predict_proba(self, X):
        values = np.asarray(X, dtype=float)
        rsi = np.nan_to_num(values[:, 7], nan=50.0)
        regime_bull = np.nan_to_num(values[:, 12], nan=0.0)
        regime_bear = np.nan_to_num(values[:, 13], nan=0.0)
        regime_range = np.nan_to_num(values[:, 14], nan=0.0)
        regime_high_vol = np.nan_to_num(values[:, 15], nan=0.0)
        regime_transition = np.nan_to_num(values[:, 16], nan=0.0)
        trend_score = (
            0.38 * np.tanh(np.nan_to_num(values[:, 11], nan=0.0) / 0.008)
            + 0.24 * np.tanh(np.nan_to_num(values[:, 6], nan=0.0) / 0.004)
            + 0.16 * np.tanh(np.nan_to_num(values[:, 20], nan=0.0) / 0.004)
            + 0.12 * np.tanh(np.nan_to_num(values[:, 17], nan=0.0) / 0.015)
            + 0.10 * np.tanh(np.nan_to_num(values[:, 18], nan=0.0) / 0.025)
        )
        range_position = np.clip(
            np.nan_to_num(values[:, 23], nan=0.0) /
            np.maximum(np.nan_to_num(values[:, 23] - values[:, 22], nan=1.0), 1e-8),
            0.0, 1.0,
        )
        mean_reversion_score = (
            -0.58 * np.tanh((rsi - 50.0) / 16.0)
            -0.42 * np.tanh((range_position - 0.5) * 3.0)
        )
        trend_regime = (regime_bull + regime_bear) > 0.5
        range_regime = regime_range > 0.5
        score = np.where(trend_regime, trend_score, np.where(range_regime, mean_reversion_score, 0.0))
        score = np.clip(score, -1.0, 1.0)
        # Stand aside in high-volatility and transition regimes until a cleaner setup appears.
        score = np.where((regime_high_vol > 0.5) | (regime_transition > 0.5), 0.0, score)
        strength = np.abs(score)
        directional = 0.34 + 0.35 * strength
        neutral = 0.55 - 0.25 * strength
        other = np.maximum(1.0 - directional - neutral, 1e-6)
        total = directional + neutral + other
        down = np.where(score < 0, directional, other) / total
        up = np.where(score > 0, directional, other) / total
        flat = neutral / total
        return np.column_stack([down, flat, up])


def _models():
    return {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "logistic_regression_unweighted": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1200, class_weight=None, C=0.3)),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=20, max_depth=7, min_samples_leaf=5,
                                             class_weight="balanced_subsample", random_state=42,
                                             n_jobs=1)),
        ]),
        "extra_trees": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", ExtraTreesClassifier(n_estimators=20, max_depth=8, min_samples_leaf=5,
                                           class_weight="balanced", random_state=42, n_jobs=1)),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingClassifier(
                max_iter=120, learning_rate=0.05, max_leaf_nodes=15,
                min_samples_leaf=40, l2_regularization=1.0,
                class_weight="balanced", random_state=42,
            )),
        ]),
        "regime_adaptive_rule": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RegimeAdaptiveRuleClassifier()),
        ]),
        "soft_voting_ensemble": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", VotingClassifier(
                estimators=[
                    ("logistic", Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5)),
                    ])),
                    ("forest", RandomForestClassifier(
                        n_estimators=15, max_depth=7, min_samples_leaf=6,
                        class_weight="balanced_subsample", random_state=43, n_jobs=1,
                    )),
                    ("extra", ExtraTreesClassifier(
                        n_estimators=15, max_depth=8, min_samples_leaf=6,
                        class_weight="balanced", random_state=43, n_jobs=1,
                    )),
                ],
                voting="soft", weights=[1, 2, 1], n_jobs=1,
            )),
        ]),
    }



def _oof_trade_metrics(candles, indices, probs, horizon, fee_bps, slippage_bps, barrier_threshold, stop_loss_atr, regimes=None, allowed_regimes=None, max_index=None, entry_confidence_threshold=ENTRY_CONFIDENCE_THRESHOLD):
    close = np.asarray([float(v["close"]) for v in candles])
    high = np.asarray([float(v["high"]) for v in candles])
    low = np.asarray([float(v["low"]) for v in candles])
    opn = np.asarray([float(v["open"]) for v in candles])
    cost = 2.0 * (fee_bps + slippage_bps) / 10000.0
    results = []
    next_free = -1
    bold = 0
    regime_values = list(regimes) if regimes is not None else ["all"] * len(indices)
    allowed = set(allowed_regimes) if allowed_regimes else None
    for idx, p, regime in zip(indices, probs, regime_values):
        k = int(np.argmax(p))
        conf = float(p[k])
        side = -1 if k == 0 else (0 if k == 1 else 1)
        if side and conf > BOLD_CONFIDENCE_THRESHOLD:
            bold += 1
        if not side or conf < float(entry_confidence_threshold) or idx <= next_free:
            continue
        if allowed is not None and regime not in allowed:
            continue
        entry_i = idx + 1
        # Never score a trade whose full evaluation horizon is unavailable.
        if entry_i + horizon - 1 >= len(close) or idx < 14:
            continue
        if max_index is not None and entry_i + horizon - 1 > int(max_index):
            continue
        tr = np.maximum(high[idx-13:idx+1] - low[idx-13:idx+1],
            np.maximum(np.abs(high[idx-13:idx+1] - close[idx-14:idx]),
                       np.abs(low[idx-13:idx+1] - close[idx-14:idx])))
        atr = float(np.mean(tr))
        entry = float(opn[entry_i])
        if atr <= 0 or entry <= 0:
            continue
        target_dist = max(1.5 * atr, entry * float(barrier_threshold))
        stop_dist = max(float(stop_loss_atr) * atr, entry * float(barrier_threshold))
        tp = entry + side * target_dist
        sl = entry - side * stop_dist
        end_i = entry_i + horizon - 1
        exit_i, exit_price, reason = end_i, float(close[end_i]), "time"
        for j in range(entry_i, end_i+1):
            take = high[j] >= tp if side > 0 else low[j] <= tp
            stop = low[j] <= sl if side > 0 else high[j] >= sl
            if take and stop:
                exit_i, exit_price, reason = j, float(sl), "same_bar_stop_first"
                break
            if stop:
                exit_i, exit_price, reason = j, float(sl), "stop"
                break
            if take:
                exit_i, exit_price, reason = j, float(tp), "target"
                break
        net = side * (exit_price / entry - 1.0) - cost
        results.append((net, conf, reason, regime))
        next_free = exit_i
    rr = np.asarray([v[0] for v in results], dtype=float)
    wins = int(np.sum(rr > 0))
    losses = rr[rr < 0]
    gains = rr[rr > 0]
    wealth = np.concatenate(([1.0], np.cumprod(1.0 + rr))) if len(rr) else np.asarray([1.0])
    peaks = np.maximum.accumulate(wealth)
    dd = float(np.min(wealth / peaks - 1.0)) if len(rr) else 0.0
    return {
        "trades": int(len(rr)), "wins": wins,
        "win_rate": float(wins/len(rr)) if len(rr) else None,
        "net_total_return": float(np.prod(1.0+rr)-1.0) if len(rr) else 0.0,
        "profit_factor": float(gains.sum()/abs(losses.sum())) if len(losses) and len(gains) else None,
        "gross_profit": float(gains.sum()),
        "gross_loss": float(abs(losses.sum())),
        "max_drawdown": dd, "expectancy_per_trade": float(rr.mean()) if len(rr) else None,
        "trade_coverage": float(len(rr)/len(indices)) if indices else 0.0,
        "bold_over_80pct_candidates": int(bold),
        "bold_over_80pct_trades": int(sum(v[1] > BOLD_CONFIDENCE_THRESHOLD for v in results)),
        "minimum_win_rate_met": bool(len(rr) >= 30 and wins/len(rr) >= 0.51) if len(rr) else False,
        "by_regime": {
            name: {
                "trades": int(len(group)),
                "wins": int(np.sum(np.asarray([v[0] for v in group]) > 0)),
                "win_rate": float(np.sum(np.asarray([v[0] for v in group]) > 0) / len(group)),
                "net_total_return": float(np.prod(1.0 + np.asarray([v[0] for v in group])) - 1.0),
                "profit_factor": (
                    float(np.asarray([v[0] for v in group if v[0] > 0]).sum() /
                          abs(np.asarray([v[0] for v in group if v[0] < 0]).sum()))
                    if any(v[0] < 0 for v in group) and any(v[0] > 0 for v in group) else None
                ),
                "gross_profit": float(sum(v[0] for v in group if v[0] > 0)),
                "gross_loss": float(abs(sum(v[0] for v in group if v[0] < 0))),
            }
            for name in sorted(set(v[3] for v in results))
            for group in [[v for v in results if v[3] == name]]
        },
    }


def train_walk_forward(candles: list[dict[str, Any]], horizon: int = 3,
                       neutral_threshold: float = 0.002,
                       artifact_path: str | None = None,
                       symbol: str = "BTCUSDT",
                       fee_bps_per_side: float = 5.0,
                       slippage_bps_per_side: float | None = None,
                       cost_buffer_bps: float = 2.0,
                        stop_loss_atr: float = 1.5,
                       entry_confidence_threshold: float | None = None) -> dict[str, Any]:
    if len(candles) < 220:
        return {"status": "insufficient_history", "required_candles": 220,
                "received_candles": len(candles), "decision": "WAIT"}

    normalized_symbol = str(symbol).upper()
    if slippage_bps_per_side is None:
        # BTC: 0.03% per side; DOGE, ZEC, and PEPE: 0.05% per side.
        slippage_bps_per_side = 3.0 if normalized_symbol == "BTCUSDT" else 5.0
    round_trip_cost_bps = 2.0 * (float(fee_bps_per_side) + float(slippage_bps_per_side))
    cost_aware_threshold = max(
        float(neutral_threshold),
        (round_trip_cost_bps + float(cost_buffer_bps)) / 10_000.0,
    )
    confidence_candidates = (
        [float(entry_confidence_threshold)]
        if entry_confidence_threshold is not None
        else [0.40, 0.42, 0.45, 0.48, 0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65, 0.68, 0.70, 0.75]
    )
    if any(value < 0.40 or value > 0.90 for value in confidence_candidates):
        raise ValueError("entry confidence thresholds must be between 0.40 and 0.90")
    x, y, indices, regimes = _dataset(candles, horizon, cost_aware_threshold)
    if len(x) < 150 or len(np.unique(y)) < 2:
        return {"status": "insufficient_class_diversity", "samples": len(x),
                "classes": sorted(int(v) for v in np.unique(y)), "decision": "WAIT"}

    # Expanding-window walk-forward validation. Each validation window is
    # strictly later than its training window, and training labels whose
    # horizon reaches the validation period are purged.
    n_samples = len(x)
    first_validation = int(n_samples * 0.40)
    fold_edges = np.asarray([first_validation, int(n_samples * 0.55), int(n_samples * 0.70), n_samples], dtype=int)
    class_order = np.asarray([-1, 0, 1], dtype=int)
    reports = {}
    fitted = {}
    fold_details = {}
    fold_probability_cache = {}

    for name in _models():
        fold_y = []
        fold_probabilities = []
        fold_regimes = []
        fold_indices = []
        details = []
        fold_metrics = []
        try:
            for fold_number in range(3):
                validation_start = int(fold_edges[fold_number])
                validation_end = int(fold_edges[fold_number + 1])
                if validation_end - validation_start < 20:
                    raise ValueError("walk-forward validation window has fewer than 20 samples")
                # Purge rows whose future label would touch or cross validation.
                eligible = np.flatnonzero(
                    np.asarray(indices[:validation_start]) + horizon < indices[validation_start]
                )
                if len(eligible) < 120:
                    raise ValueError("purged training window has fewer than 120 samples")
                train_x, train_y = x[eligible], y[eligible]
                valid_x = x[validation_start:validation_end]
                valid_y = y[validation_start:validation_end]
                if len(np.unique(train_y)) < 2:
                    raise ValueError("training window has fewer than two classes")
                model = _models()[name]
                model.fit(train_x, train_y)
                raw = model.predict_proba(valid_x)
                trained_classes = model.named_steps["model"].classes_
                # Align every fold to a fixed [-1, 0, +1] class order.
                aligned = np.full((len(valid_x), len(class_order)), 1e-8, dtype=float)
                for col, klass in enumerate(trained_classes):
                    aligned[:, int(np.where(class_order == int(klass))[0][0])] = raw[:, col]
                aligned /= aligned.sum(axis=1, keepdims=True)
                fold_y.append(valid_y)
                fold_probabilities.append(aligned)
                fold_regimes.extend(regimes[validation_start:validation_end])
                fold_indices.extend(indices[validation_start:validation_end])
                fold_predicted = class_order[np.argmax(aligned, axis=1)]
                fold_metrics.append({
                    "fold": fold_number + 1,
                    "test_samples": int(len(valid_y)),
                    "accuracy": float(accuracy_score(valid_y, fold_predicted)),
                    "balanced_accuracy": float(balanced_accuracy_score(valid_y, fold_predicted)),
                    "log_loss": float(log_loss(valid_y, aligned, labels=class_order)),
                    "oof_trading": _oof_trade_metrics(
                        candles, indices[validation_start:validation_end], aligned,
                        horizon, float(fee_bps_per_side), float(slippage_bps_per_side),
                        cost_aware_threshold, stop_loss_atr,
                        regimes[validation_start:validation_end],
                        max_index=int(indices[validation_end - 1]),
                        entry_confidence_threshold=confidence_candidates[0],
                    ),
                })
                details.append({
                    "fold": fold_number + 1,
                    "train_samples": int(len(train_y)),
                    "validation_samples": int(len(valid_y)),
                    "train_end_index": int(indices[eligible[-1]]),
                    "validation_start_index": int(indices[validation_start]),
                    "validation_end_index": int(indices[validation_end - 1]),
                })

            observed_y = np.concatenate(fold_y)
            observed_probabilities = np.vstack(fold_probabilities)
            predicted = class_order[np.argmax(observed_probabilities, axis=1)]
            trading = _oof_trade_metrics(
                candles, fold_indices, observed_probabilities, horizon,
                float(fee_bps_per_side), float(slippage_bps_per_side),
                cost_aware_threshold, stop_loss_atr, fold_regimes,
                entry_confidence_threshold=confidence_candidates[0],
            )
            reports[name] = {
                "oof_trading": trading,
                "accuracy": float(accuracy_score(observed_y, predicted)),
                "balanced_accuracy": float(balanced_accuracy_score(observed_y, predicted)),
                "log_loss": float(log_loss(observed_y, observed_probabilities, labels=class_order)),
                "test_samples": int(len(observed_y)),
                "trained_classes": [CLASS_NAMES[int(c)] for c in class_order],
                "validation_folds": 3,
                "fold_metrics": fold_metrics,
            }
            per_regime = {}
            regime_array = np.asarray(fold_regimes)
            for regime_name in REGIME_NAMES:
                mask = regime_array == regime_name
                if int(mask.sum()) >= 5:
                    per_regime[regime_name] = {
                        "samples": int(mask.sum()),
                        "accuracy": float(accuracy_score(observed_y[mask], predicted[mask])),
                    }
                else:
                    per_regime[regime_name] = {"samples": int(mask.sum()), "status": "insufficient_samples"}
            reports[name]["per_regime"] = per_regime
            fold_details[name] = details
            fold_probability_cache[name] = fold_probabilities
            fitted[name] = float(reports[name]["log_loss"])
        except Exception as exc:
            reports[name] = {
                "status": "validation_failed",
                "reason": f"{type(exc).__name__}: {str(exc)[:180]}",
            }

    if not fitted:
        return {
            "status": "all_models_failed",
            "models": reports,
            "validation": {"method": "three_stage_expanding_walk_forward_with_two_inner_folds_and_untouched_final_holdout", "folds": 3},
            "decision": "WAIT",
        }

    # Folds 1-2 are inner selection data; fold 3 is the later untouched approval holdout.
    def fold_trading(model_name, fold_number, threshold, allowed_regimes=None, stop_loss=stop_loss_atr):
        start = int(fold_edges[fold_number])
        end = int(fold_edges[fold_number + 1])
        return _oof_trade_metrics(
            candles, indices[start:end], fold_probability_cache[model_name][fold_number],
            horizon, float(fee_bps_per_side), float(slippage_bps_per_side),
            cost_aware_threshold, stop_loss, regimes[start:end], allowed_regimes,
            max_index=int(indices[end - 1]),
            entry_confidence_threshold=float(threshold),
        )

    threshold_selection_reports = {}
    selected_thresholds = {}
    selected_stop_losses = {}
    stop_loss_candidates = [0.75, 1.0, 1.25, 1.5, 2.0]
    for model_name in fitted:
        candidate_reports = {}
        for threshold in confidence_candidates:
            for candidate_stop in stop_loss_candidates:
                inner_parts = [
                    fold_trading(model_name, fold, threshold, stop_loss=candidate_stop)
                    for fold in (0, 1)
                ]
                trades = sum(int(part.get("trades", 0)) for part in inner_parts)
                wins = sum(int(part.get("wins", 0)) for part in inner_parts)
                gross_profit = sum(float(part.get("gross_profit", 0.0)) for part in inner_parts)
                gross_loss = sum(float(part.get("gross_loss", 0.0)) for part in inner_parts)
                net_return = float(np.prod([1.0 + float(part.get("net_total_return", 0.0)) for part in inner_parts]) - 1.0)
                win_rate = float(wins / trades) if trades else None
                profit_factor = gross_profit / gross_loss if gross_loss > 0 else None
                key = f"{threshold}|{candidate_stop}"
                candidate_reports[key] = {
                    "trades": trades, "wins": wins, "win_rate": win_rate,
                    "net_total_return": net_return, "profit_factor": profit_factor,
                }
        def candidate_score(key):
            metrics = candidate_reports[key]
            trades = int(metrics["trades"])
            win_rate = float(metrics["win_rate"] or 0.0)
            net_return = float(metrics["net_total_return"])
            profit_factor = float(metrics["profit_factor"] or 0.0)
            quality = win_rate >= 0.51 and net_return > 0.0 and profit_factor >= 1.20
            return (1 if trades >= 30 else 0, 1 if quality and trades >= 30 else 0,
                    trades if trades >= 30 else 0, net_return, profit_factor, win_rate)
        selected_key = max(candidate_reports, key=candidate_score)
        selected_threshold, selected_stop = (float(v) for v in selected_key.split("|"))
        selected_thresholds[model_name] = selected_threshold
        selected_stop_losses[model_name] = selected_stop
        threshold_selection_reports[model_name] = {
            "selected_threshold": selected_threshold,
            "selected_stop_loss_atr": selected_stop,
            "candidates": candidate_reports,
            "selection_source": "inner_folds_1_and_2_only",
        }
        for fold_number in range(3):
            reports[model_name]["fold_metrics"][fold_number]["oof_trading"] = fold_trading(
                model_name, fold_number, selected_threshold, stop_loss=selected_stop
            )
        all_probabilities = np.vstack(fold_probability_cache[model_name])
        reports[model_name]["oof_trading"] = _oof_trade_metrics(
            candles, fold_indices, all_probabilities, horizon,
            float(fee_bps_per_side), float(slippage_bps_per_side),
            cost_aware_threshold, selected_stop, fold_regimes,
            entry_confidence_threshold=selected_threshold,
        )

    def aggregate_inner_trading(model_name):
        inner = [reports[model_name]["fold_metrics"][i]["oof_trading"] for i in (0, 1)]
        trades = sum(int(v.get("trades", 0)) for v in inner)
        wins = sum(int(v.get("wins", 0)) for v in inner)
        gross_profit = sum(float(v.get("gross_profit", 0.0)) for v in inner)
        gross_loss = sum(float(v.get("gross_loss", 0.0)) for v in inner)
        net_return = float(np.prod([1.0 + float(v.get("net_total_return", 0.0)) for v in inner]) - 1.0)
        return {
            "trades": trades,
            "wins": wins,
            "win_rate": float(wins / trades) if trades else None,
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "profit_factor": gross_profit / gross_loss if gross_loss > 0 else None,
            "net_total_return": net_return,
        }

    def aggregate_inner_regimes(model_name):
        inner_by_fold = [
            reports[model_name]["fold_metrics"][i]["oof_trading"].get("by_regime", {})
            for i in (0, 1)
        ]
        aggregate = {}
        for regime_name in REGIME_NAMES:
            parts = [fold.get(regime_name, {}) for fold in inner_by_fold]
            trades = sum(int(part.get("trades", 0)) for part in parts)
            if not trades:
                continue
            wins = sum(int(part.get("wins", 0)) for part in parts)
            gross_profit = sum(float(part.get("gross_profit", 0.0)) for part in parts)
            gross_loss = sum(float(part.get("gross_loss", 0.0)) for part in parts)
            aggregate[regime_name] = {
                "trades": trades,
                "wins": wins,
                "win_rate": float(wins / trades),
                "net_total_return": float(np.prod([1.0 + float(part.get("net_total_return", 0.0)) for part in parts if part.get("trades", 0)]) - 1.0),
                "profit_factor": gross_profit / gross_loss if gross_loss > 0 else None,
                "gross_profit": gross_profit,
                "gross_loss": gross_loss,
            }
        return aggregate

    inner_scores = {name: aggregate_inner_trading(name) for name in fitted}
    def inner_trading_score(model_name):
        trade = inner_scores[model_name]
        has_minimum_activity = int(trade.get("trades", 0)) >= 30
        return (
            1 if has_minimum_activity else 0,
            float(trade.get("net_total_return", 0.0)),
            float(trade.get("profit_factor") or 0.0),
            float(reports[model_name]["fold_metrics"][0]["balanced_accuracy"]),
        )
    winner = max(fitted, key=inner_trading_score)
    selected_entry_confidence_threshold = selected_thresholds[winner]
    selected_stop_loss_atr = selected_stop_losses[winner]
    final_model = _models()[winner]
    final_model.fit(x, y)
    final_model.entry_confidence_threshold = float(selected_entry_confidence_threshold)
    winner_report = reports[winner]
    inner_regime_stats = aggregate_inner_regimes(winner)
    selected_regimes = [
        name for name, stats in inner_regime_stats.items()
        if int(stats.get("trades", 0)) >= 30
        and float(stats.get("win_rate") or 0.0) >= 0.55
        and float(stats.get("net_total_return", 0.0)) > 0.0
        and isinstance(stats.get("profit_factor"), (int, float))
        and float(stats["profit_factor"]) >= 1.20
    ]
    if selected_regimes:
        holdout_start, holdout_end = int(fold_edges[2]), int(fold_edges[3])
        winner_report["fold_metrics"][2]["oof_trading"] = _oof_trade_metrics(
            candles, indices[holdout_start:holdout_end],
            fold_probability_cache[winner][2],
            horizon, float(fee_bps_per_side), float(slippage_bps_per_side),
            cost_aware_threshold, selected_stop_loss_atr,
            regimes[holdout_start:holdout_end], selected_regimes,
            max_index=int(indices[holdout_end - 1]),
            entry_confidence_threshold=selected_entry_confidence_threshold,
        )
    outer_holdout = winner_report["fold_metrics"][2]
    candidate_balanced_accuracy = float(outer_holdout["balanced_accuracy"])
    candidate_log_loss = float(outer_holdout["log_loss"])
    trading_report = outer_holdout["oof_trading"]
    pf = trading_report.get("profit_factor")
    gate_passed = (
        int(trading_report.get("trades", 0)) >= 30
        and float(trading_report.get("win_rate") or 0.0) >= 0.51
        and float(trading_report.get("net_total_return", 0.0)) > 0.0
        and isinstance(pf, (int, float)) and float(pf) >= 1.20
        and float(trading_report.get("max_drawdown", -1.0)) >= -0.20
        and candidate_balanced_accuracy >= 0.40
        and candidate_log_loss <= 1.05
    )
    holdout_candidates = []
    for model_name in fitted:
        holdout = reports[model_name]["fold_metrics"][2]
        trade = holdout["oof_trading"]
        if (
            int(trade.get("trades", 0)) >= 30
            and float(trade.get("win_rate") or 0.0) >= 0.51
            and float(trade.get("net_total_return", 0.0)) > 0.0
            and isinstance(trade.get("profit_factor"), (int, float))
            and float(trade["profit_factor"]) >= 1.20
            and float(trade.get("max_drawdown", -1.0)) >= -0.20
            and float(holdout["balanced_accuracy"]) >= 0.40
            and float(holdout["log_loss"]) <= 1.05
        ):
            holdout_candidates.append(model_name)
    model_gate = {
        "passed": gate_passed,
        "minimum_oof_trades": 30,
        "minimum_oof_net_win_rate": 0.51,
        "minimum_oof_net_total_return": 0.0,
        "minimum_profit_factor": 1.20,
        "maximum_drawdown_abs": 0.20,
        "minimum_balanced_accuracy": 0.40,
        "maximum_log_loss": 1.05,
        "observed_oof_trading": trading_report,
        "classification_diagnostics": {
            "balanced_accuracy": candidate_balanced_accuracy,
            "log_loss": candidate_log_loss,
        },
        "selection_method": "best_aggregated_inner_folds_net_trading_return_then_untouched_outer_holdout",
        "selected_entry_confidence_threshold": float(selected_entry_confidence_threshold),
        "selected_stop_loss_atr": float(selected_stop_loss_atr),
        "confidence_threshold_selection": {
            "method": "inner_fold_grid_search" if entry_confidence_threshold is None else "fixed_user_supplied",
            "candidate_thresholds": confidence_candidates,
            "selected_by_model": threshold_selection_reports,
        },
        "selection_folds": [1, 2],
        "approval_fold": 3,
        "selected_regimes": selected_regimes or list(REGIME_NAMES),
        "regime_filter_applied": bool(selected_regimes),
        "models_passing_outer_holdout_gates": sorted(holdout_candidates),
        "passed": gate_passed,
        "reason": "passed_untouched_outer_holdout_gates" if gate_passed else "rejected_below_untouched_outer_holdout_gates",
        "live_approval": False,
    }
    artifact = None
    if artifact_path and gate_passed:
        target = Path(artifact_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(final_model, target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        artifact = {"path": str(target), "sha256": digest, "role": "research_candidate_not_live_approved"}
    # The latest candle has no future label; calculate its features from data
    # available up to and including that candle only.
    close = np.asarray([float(c["close"]) for c in candles], dtype=float)
    high = np.asarray([float(c["high"]) for c in candles], dtype=float)
    low = np.asarray([float(c["low"]) for c in candles], dtype=float)
    opn = np.asarray([float(c["open"]) for c in candles], dtype=float)
    volume = np.asarray([float(c["volume"]) for c in candles], dtype=float)
    i = len(close)-1
    def ret(k): return close[i]/close[i-k]-1.0
    e12, e26 = _ema_last(close[:i+1], 12), _ema_last(close[:i+1], 26)
    e20, e50 = _ema_last(close[:i+1], 20), _ema_last(close[:i+1], 50)
    ch = np.diff(close[i-14:i+1]); g=np.maximum(ch,0).mean(); l=np.maximum(-ch,0).mean()
    rsi = 100.0 if l == 0 and g > 0 else (50.0 if l == 0 else 100.0-100.0/(1.0+g/l))
    vm = volume[i-19:i+1].mean()
    latest_regime = _regime_series(close)[-1]
    latest_row = np.asarray([[ret(1),ret(3),ret(6),(high[i]-low[i])/close[i],
        (close[i]-opn[i])/close[i],(e12-e26)/close[i],(e20-e50)/close[i],rsi,
        np.std(np.diff(np.log(close[i-14:i+1])),),volume[i]/vm if vm>0 else 0.0,
        (close[i]-low[i])/(high[i]-low[i]) if high[i]>low[i] else 0.5,ret(12),
        *_regime_vector(latest_regime),ret(24),ret(48),
        float(np.mean(np.maximum(high[i-13:i+1]-low[i-13:i+1],
            np.maximum(np.abs(high[i-13:i+1]-close[i-14:i]),np.abs(low[i-13:i+1]-close[i-14:i]))))/close[i]),
        float((e20/_ema_last(close[:i-4],20))-1.0),
        float((e50/_ema_last(close[:i-9],50))-1.0),
        float(close[i]/np.max(high[i-19:i+1])-1.0),
        float(close[i]/np.min(low[i-19:i+1])-1.0),
        float((volume[i]-vm)/(np.std(volume[i-19:i+1])+1e-12)),
        float((high[i]-max(opn[i],close[i]))/close[i]),
        float((min(opn[i],close[i])-low[i])/close[i]),
        float(np.std(np.diff(np.log(close[i-48:i+1])))),
]])
    proba = final_model.predict_proba(latest_row)[0]
    model_classes = final_model.named_steps["model"].classes_
    probabilities = {CLASS_NAMES[int(c)]: float(p) for c,p in zip(model_classes,proba)}
    direction = max(probabilities, key=probabilities.get)
    confidence = probabilities[direction]
    regime_eligible = not selected_regimes or latest_regime in selected_regimes
    decision = direction.upper() if gate_passed and regime_eligible and confidence >= float(entry_confidence_threshold) and direction != "neutral" else "WAIT"
    confidence_tier = (
        "BOLD" if decision != "WAIT" and confidence > BOLD_CONFIDENCE_THRESHOLD
        else ("STANDARD" if decision != "WAIT" else "NO_SIGNAL")
    )
    return {
        "status": "evaluated",
        "target_definition": {
            "horizon_candles": horizon,
            "base_neutral_band_abs_return": float(neutral_threshold),
            "effective_neutral_band_abs_return": cost_aware_threshold,
            "cost_aware_labels": True,
            "symbol": normalized_symbol,
            "fee_bps_per_side": float(fee_bps_per_side),
            "slippage_bps_per_side": float(slippage_bps_per_side),
            "round_trip_cost_bps": round_trip_cost_bps,
            "cost_buffer_bps": float(cost_buffer_bps),
            "stop_loss_atr": float(selected_stop_loss_atr),
            "label_method": "first_touch_symmetric_max_1.5_ATR_or_cost_aware_neutral_band_with_conservative_same_candle_tie",
            "expiry_fallback": "cost_adjusted_close_return",
        },
        "validation": {
            "method": "three_stage_expanding_walk_forward_with_two_inner_folds_and_untouched_final_holdout",
            "folds": 3,
            "selection_folds": [1, 2],
            "approval_fold": 3,
            "fold_details": fold_details.get(winner, []),
            "test_samples": int(winner_report["fold_metrics"][2]["test_samples"]),
            "no_random_shuffle": True,
            "model_selection": "best_aggregated_inner_folds_net_trading_return_then_untouched_outer_holdout",
        },
        "models": reports,
        "selected_model": winner,
        "model_artifact": artifact,
        "model_gate": model_gate,
        "latest_probabilities": probabilities,
        "latest_class": direction,
        "market_regime": latest_regime,
        "regime_method": "causal_ema_momentum_and_rolling_volatility",
        "confidence": confidence,
        "confidence_percent": round(confidence * 100.0, 2),
        "confidence_tier": confidence_tier,
        "confidence_thresholds": {
            "entry_minimum": float(selected_entry_confidence_threshold),
            "bold_strictly_above": BOLD_CONFIDENCE_THRESHOLD,
        },
        "decision": decision,
        "warning": "Research-only model. Labels use a neutral band no smaller than estimated round-trip fees and slippage plus a safety buffer. The gate also requires at least 30 non-overlapping OOF paper trades, a net win rate of at least 51%, and positive compounded net return; spread and market impact may differ. No orders are placed.",
        "feature_names": list(FEATURE_NAMES),
    }


def is_compatible_artifact(artifact_path: str) -> bool:
    """Return whether a persisted candidate matches the current 17-feature schema."""
    try:
        model = joblib.load(artifact_path)
        imputer = model.named_steps.get("imputer") if hasattr(model, "named_steps") else None
        fitted_features = len(imputer.statistics_) if imputer is not None and hasattr(imputer, "statistics_") else None
        return fitted_features == len(FEATURE_NAMES)
    except Exception:
        return False


def predict_from_artifact(candles: list[dict[str, Any]], artifact_path: str) -> dict[str, Any]:
    """Predict the next horizon class from a previously validated, persisted model."""
    if len(candles) < 70:
        return {"status": "insufficient_history", "decision": "WAIT"}
    model = joblib.load(artifact_path)
    close = np.asarray([float(c["close"]) for c in candles], dtype=float)
    high = np.asarray([float(c["high"]) for c in candles], dtype=float)
    low = np.asarray([float(c["low"]) for c in candles], dtype=float)
    opn = np.asarray([float(c["open"]) for c in candles], dtype=float)
    volume = np.asarray([float(c["volume"]) for c in candles], dtype=float)
    i = len(close) - 1

    def ret(k: int) -> float:
        return close[i] / close[i-k] - 1.0

    ema12_series, ema26_series = _ema_series(close, 12), _ema_series(close, 26)
    e12, e26 = ema12_series[i], ema26_series[i]
    e20, e50 = _ema_last(close[:i+1], 20), _ema_last(close[:i+1], 50)
    changes = np.diff(close[i-14:i+1])
    gains, losses = np.maximum(changes, 0).mean(), np.maximum(-changes, 0).mean()
    rsi = 100.0 if losses == 0 and gains > 0 else (50.0 if losses == 0 else 100.0 - 100.0/(1.0+gains/losses))
    vol_mean = float(volume[i-19:i+1].mean())
    regime = _regime_at(close, i)
    row = np.asarray([[
        ret(1), ret(3), ret(6), (high[i]-low[i])/close[i],
        (close[i]-opn[i])/close[i], (e12-e26)/close[i], (e20-e50)/close[i],
        rsi, float(np.std(np.diff(np.log(close[i-14:i+1])))),
        float(volume[i]/vol_mean) if vol_mean > 0 else 0.0,
        (close[i]-low[i])/(high[i]-low[i]) if high[i] > low[i] else 0.5,
        ret(12), *_regime_vector(regime),
        ret(24), ret(48),
        float(np.mean(np.maximum(high[i-13:i+1]-low[i-13:i+1],
            np.maximum(np.abs(high[i-13:i+1]-close[i-14:i]),np.abs(low[i-13:i+1]-close[i-14:i]))))/close[i]),
        float((e20/_ema_last(close[:i-4],20))-1.0),
        float((e50/_ema_last(close[:i-9],50))-1.0),
        float(close[i]/np.max(high[i-19:i+1])-1.0),
        float(close[i]/np.min(low[i-19:i+1])-1.0),
        float((volume[i]-vol_mean)/(np.std(volume[i-19:i+1])+1e-12)),
        float((high[i]-max(opn[i],close[i]))/close[i]),
        float((min(opn[i],close[i])-low[i])/close[i]),
        float(np.std(np.diff(np.log(close[i-48:i+1])))),
    ]], dtype=float)
    # Persistent Railway volumes can contain candidates from an older feature schema.
    # Reject stale artifacts safely instead of failing the public signal endpoint.
    imputer = model.named_steps.get("imputer") if hasattr(model, "named_steps") else None
    fitted_features = len(imputer.statistics_) if imputer is not None and hasattr(imputer, "statistics_") else None
    if fitted_features is not None and fitted_features != row.shape[1]:
        return {"status": "incompatible_artifact", "decision": "WAIT",
                "expected_features": fitted_features, "current_features": int(row.shape[1])}
    probabilities_array = model.predict_proba(row)[0]
    classes = model.named_steps["model"].classes_
    probabilities = {CLASS_NAMES[int(c)]: float(p) for c, p in zip(classes, probabilities_array)}
    direction = max(probabilities, key=probabilities.get)
    confidence = probabilities[direction]
    artifact_threshold = float(getattr(model, "entry_confidence_threshold", ENTRY_CONFIDENCE_THRESHOLD))
    decision = direction.upper() if direction != "neutral" and confidence >= artifact_threshold else "WAIT"
    return {
        "status": "loaded_validated_artifact",
        "horizon_candles": int(re.search(r"_h(\d+)_", Path(artifact_path).name).group(1)) if re.search(r"_h(\d+)_", Path(artifact_path).name) else 3,
        "decision": decision,
        "predicted_class": direction,
        "confidence": confidence,
        "confidence_percent": round(confidence * 100.0, 2),
        "entry_confidence_threshold": artifact_threshold,
        "confidence_tier": "BOLD" if decision != "WAIT" and confidence > BOLD_CONFIDENCE_THRESHOLD else ("STANDARD" if decision != "WAIT" else "NO_SIGNAL"),
        "probabilities": probabilities,
        "market_regime": regime,
        "artifact": str(artifact_path),
    }
