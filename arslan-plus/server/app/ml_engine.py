from __future__ import annotations

from typing import Any
from pathlib import Path
from itertools import product
import hashlib
import re

import joblib

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


class WeightedGradientBoostingClassifier:
    """Gradient boosting with training-fold-only inverse-frequency sample weights."""

    def __init__(self):
        self.model_ = None
        self.classes_ = None

    def fit(self, x, y):
        weights = compute_sample_weight("balanced", y)
        self.model_ = GradientBoostingClassifier(
            n_estimators=40, learning_rate=0.03, max_depth=2,
            min_samples_leaf=30, subsample=0.8, max_features=0.8,
            random_state=44,
        )
        self.model_.fit(x, y, sample_weight=weights)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, x):
        return self.model_.predict_proba(x)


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
    "return_96", "return_192", "return_384", "ema_gap_50_200",
    "ema200_slope_24", "volatility_ratio_14_48",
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


def _dataset(candles: list[dict[str, Any]], horizon: int, threshold: float,
             stop_loss_atr: float = 1.5, target_atr: float = 1.5):
    close = np.asarray([float(c["close"]) for c in candles], dtype=float)
    high = np.asarray([float(c["high"]) for c in candles], dtype=float)
    low = np.asarray([float(c["low"]) for c in candles], dtype=float)
    opn = np.asarray([float(c["open"]) for c in candles], dtype=float)
    volume = np.asarray([float(c["volume"]) for c in candles], dtype=float)
    rows, labels, indices = [], [], []
    regimes = _regime_series(close)
    ema12_series, ema26_series = _ema_series(close, 12), _ema_series(close, 26)
    ema20_series, ema50_series = _ema_series(close, 20), _ema_series(close, 50)
    ema200_series = _ema_series(close, 200)

    # Every feature at t uses data no later than t. The label uses t+horizon.
    for i in range(384, len(close) - horizon):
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
            ret(96), ret(192), ret(384),
            float((ema50_series[i]-ema200_series[i])/close[i]),
            float(ema200_series[i]/ema200_series[i-24]-1.0),
            float(np.std(np.diff(np.log(close[i-13:i+1]))) /
                  (np.std(np.diff(np.log(close[i-47:i+1]))) + 1e-12)),
        ])
        # Match the executable OOF trade: enter at the next candle open,
        # size barriers from ATR known at t, and inspect the next horizon candles.
        entry = float(opn[i + 1])
        target_dist = max(float(target_atr) * atr, entry * threshold)
        stop_dist = max(float(stop_loss_atr) * atr, entry * threshold)
        upper, lower = entry + target_dist, entry - stop_dist
        outcome = 0
        for j in range(i + 1, i + horizon + 1):
            # Keep labels consistent with execution: a gap through a barrier
            # is resolved at the observed open before intrabar high/low checks.
            bar_open = float(opn[j])
            if (bar_open >= upper):
                outcome = 1
                break
            if (bar_open <= lower):
                outcome = -1
                break
            hit_up, hit_down = high[j] >= upper, low[j] <= lower
            if hit_up and hit_down:
                # Ambiguous intrabar ordering is resolved as stop-loss first.
                outcome = -1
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
        "weighted_gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", WeightedGradientBoostingClassifier()),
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



def _oof_trade_metrics(candles, indices, probs, horizon, fee_bps, slippage_bps, barrier_threshold, stop_loss_atr, regimes=None, allowed_regimes=None, max_index=None, confidence_threshold=ENTRY_CONFIDENCE_THRESHOLD, target_atr=1.5):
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
        if not side or conf < float(confidence_threshold) or idx <= next_free:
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
        target_dist = max(float(target_atr) * atr, entry * float(barrier_threshold))
        stop_dist = max(float(stop_loss_atr) * atr, entry * float(barrier_threshold))
        tp = entry + side * target_dist
        sl = entry - side * stop_dist
        end_i = entry_i + horizon - 1
        exit_i, exit_price, reason = end_i, float(close[end_i]), "time"
        for j in range(entry_i, end_i+1):
            # Opening gaps execute at the observed open, not at an unreachable
            # stop/target price. This is conservative for adverse gaps.
            bar_open = float(opn[j])
            if (side > 0 and bar_open <= sl) or (side < 0 and bar_open >= sl):
                exit_i, exit_price, reason = j, bar_open, "gap_stop"
                break
            if (side > 0 and bar_open >= tp) or (side < 0 and bar_open <= tp):
                exit_i, exit_price, reason = j, bar_open, "gap_target"
                break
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


def _fit_platt_calibrators(probabilities: np.ndarray, labels: np.ndarray, class_order: np.ndarray):
    calibrators = []
    for column, class_value in enumerate(class_order):
        binary_labels = (labels == class_value).astype(int)
        if len(np.unique(binary_labels)) < 2:
            return None
        calibrator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
        calibrator.fit(np.asarray(probabilities[:, column]).reshape(-1, 1), binary_labels)
        calibrators.append(calibrator)
    return calibrators


def _apply_platt_calibrators(probabilities: np.ndarray, calibrators) -> np.ndarray:
    calibrated = np.column_stack([
        calibrator.predict_proba(np.asarray(probabilities[:, column]).reshape(-1, 1))[:, 1]
        for column, calibrator in enumerate(calibrators)
    ])
    calibrated = np.clip(calibrated, 1e-12, None)
    return calibrated / calibrated.sum(axis=1, keepdims=True)


def _apply_class_bias(probabilities: np.ndarray, bias: list[float] | tuple[float, ...]) -> np.ndarray:
    adjusted = np.asarray(probabilities, dtype=float) * np.asarray(bias, dtype=float)[None, :]
    adjusted = np.clip(adjusted, 1e-12, None)
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def _apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    values = np.log(np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0)) / float(temperature)
    values -= np.max(values, axis=1, keepdims=True)
    exp_values = np.exp(values)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


def train_walk_forward(candles: list[dict[str, Any]], horizon: int = 3,
                       neutral_threshold: float = 0.002,
                       artifact_path: str | None = None,
                       symbol: str = "BTCUSDT",
                       timeframe: str = "15m",
                       provider: str = "unknown",
                       fee_bps_per_side: float = 5.0,
                       slippage_bps_per_side: float | None = None,
                       cost_buffer_bps: float = 2.0,
                        stop_loss_atr: float = 1.5,
                        target_atr: float = 1.5,
                        regime_filter: bool = True) -> dict[str, Any]:
    if len(candles) < 400:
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
    x, y, indices, regimes = _dataset(
        candles, horizon, cost_aware_threshold,
        stop_loss_atr=stop_loss_atr, target_atr=target_atr,
    )
    if len(x) < 150 or len(np.unique(y)) < 2:
        return {"status": "insufficient_class_diversity", "samples": len(x),
                "classes": sorted(int(v) for v in np.unique(y)), "decision": "WAIT"}

    # Expanding-window walk-forward validation. Each validation window is
    # strictly later than its training window, and training labels whose
    # horizon reaches the validation period are purged.
    n_samples = len(x)
    first_validation = int(n_samples * 0.35)
    fold_edges = np.asarray([
        first_validation, int(n_samples * 0.50), int(n_samples * 0.65),
        int(n_samples * 0.80), n_samples,
    ], dtype=int)
    class_order = np.asarray([-1, 0, 1], dtype=int)
    reports = {}
    fitted = {}
    fold_details = {}
    fold_probability_cache = {}
    platt_calibrator_cache = {}

    for name in _models():
        fold_y = []
        fold_probabilities = []
        fold_regimes = []
        fold_indices = []
        details = []
        fold_metrics = []
        try:
            for fold_number in range(4):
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
                fold_regimes.extend(
                    np.asarray(regimes)[np.asarray(indices[validation_start:validation_end], dtype=int)]
                )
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
                        np.asarray(regimes)[np.asarray(indices[validation_start:validation_end], dtype=int)],
                        max_index=int(indices[validation_end - 1]),
                        target_atr=target_atr,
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

            # Fit probability calibration on fold 1 and tune temperature on fold 2.
            # Fold 3 selects the trading threshold; fold 4 remains untouched.
            class_bias = [1.0, 1.0, 1.0]
            if len(fold_probabilities) >= 2:
                p1, p2 = fold_probabilities[0], fold_probabilities[1]
                y1, y2 = fold_y[0], fold_y[1]
                raw_loss2 = float(log_loss(y2, p2, labels=class_order))
                raw_ba2 = float(balanced_accuracy_score(y2, class_order[np.argmax(p2, axis=1)]))
                bias_candidates = []
                for bias_tuple in product((0.7, 0.85, 1.0, 1.15, 1.3), repeat=3):
                    calibrated1 = _apply_class_bias(p1, bias_tuple)
                    bias_candidates.append((
                        float(log_loss(y1, calibrated1, labels=class_order)),
                        bias_tuple,
                    ))
                bias_candidates.sort(key=lambda item: item[0])
                best_bias_loss, best_bias = raw_loss2, class_bias
                for _, bias_tuple in bias_candidates[:20]:
                    calibrated2 = _apply_class_bias(p2, bias_tuple)
                    candidate_loss = float(log_loss(y2, calibrated2, labels=class_order))
                    candidate_ba = float(balanced_accuracy_score(y2, class_order[np.argmax(calibrated2, axis=1)]))
                    if candidate_ba >= raw_ba2 - 0.005 and candidate_loss < best_bias_loss - 0.001:
                        best_bias_loss, best_bias = candidate_loss, list(bias_tuple)
                class_bias = best_bias

            biased_fold_probabilities = [
                _apply_class_bias(probabilities, class_bias) for probabilities in fold_probabilities
            ]
            platt_calibrators = None
            if len(biased_fold_probabilities) >= 2:
                candidate_calibrators = _fit_platt_calibrators(
                    biased_fold_probabilities[0], fold_y[0], class_order
                )
                if candidate_calibrators:
                    raw2 = biased_fold_probabilities[1]
                    calibrated2 = _apply_platt_calibrators(raw2, candidate_calibrators)
                    raw_loss = float(log_loss(fold_y[1], raw2, labels=class_order))
                    calibrated_loss = float(log_loss(fold_y[1], calibrated2, labels=class_order))
                    raw_ba = float(balanced_accuracy_score(
                        fold_y[1], class_order[np.argmax(raw2, axis=1)]
                    ))
                    calibrated_ba = float(balanced_accuracy_score(
                        fold_y[1], class_order[np.argmax(calibrated2, axis=1)]
                    ))
                    if calibrated_loss < raw_loss - 0.001 and calibrated_ba >= raw_ba - 0.005:
                        platt_calibrators = candidate_calibrators

            if platt_calibrators:
                calibrated_fold_probabilities = [
                    _apply_platt_calibrators(probabilities, platt_calibrators)
                    for probabilities in biased_fold_probabilities
                ]
            else:
                calibrated_fold_probabilities = biased_fold_probabilities

            temperature = 1.0
            if len(biased_fold_probabilities) >= 2:
                p2, y2 = calibrated_fold_probabilities[1], fold_y[1]
                raw_loss = float(log_loss(y2, p2, labels=class_order))
                raw_ba = float(balanced_accuracy_score(y2, class_order[np.argmax(p2, axis=1)]))
                best_loss, best_temperature = raw_loss, 1.0
                for candidate_temperature in (0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5):
                    calibrated = _apply_temperature(p2, candidate_temperature)
                    candidate_loss = float(log_loss(y2, calibrated, labels=class_order))
                    candidate_ba = float(balanced_accuracy_score(y2, class_order[np.argmax(calibrated, axis=1)]))
                    if candidate_ba >= raw_ba - 0.005 and candidate_loss < best_loss - 0.001:
                        best_loss, best_temperature = candidate_loss, candidate_temperature
                temperature = best_temperature

            adjusted_fold_probabilities = [
                fold_probabilities[0],
                *[
                    _apply_temperature(probabilities, temperature)
                    for probabilities in calibrated_fold_probabilities[1:]
                ],
            ]
            platt_calibrator_cache[name] = platt_calibrators
            observed_y = np.concatenate(fold_y)
            observed_probabilities = np.vstack(adjusted_fold_probabilities)
            predicted = class_order[np.argmax(observed_probabilities, axis=1)]
            # Choose the entry-confidence cutoff on inner folds only. Prefer
            # thresholds that meet all trading gates before optimizing return.
            inner_max_index = int(indices[fold_edges[3] - 1])
            selection_start = int(fold_edges[2] - fold_edges[0])
            selection_end = int(fold_edges[3] - fold_edges[0])
            threshold_candidates = []
            for candidate_threshold in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
                candidate_trade = _oof_trade_metrics(
                    candles, fold_indices[selection_start:selection_end],
                    adjusted_fold_probabilities[2], horizon,
                    float(fee_bps_per_side), float(slippage_bps_per_side),
                    cost_aware_threshold, stop_loss_atr,
                    fold_regimes[selection_start:selection_end],
                    max_index=inner_max_index, confidence_threshold=candidate_threshold,
                    target_atr=target_atr,
                )
                trades = int(candidate_trade.get("trades", 0))
                pf = candidate_trade.get("profit_factor")
                passed_inner = (
                    trades >= 30
                    and float(candidate_trade.get("win_rate") or 0.0) >= 0.51
                    and float(candidate_trade.get("net_total_return", 0.0)) > 0.0
                    and isinstance(pf, (int, float)) and float(pf) >= 1.20
                    and float(candidate_trade.get("max_drawdown", -1.0)) >= -0.20
                )
                win_rate = float(candidate_trade.get("win_rate") or 0.0)
                net_return = float(candidate_trade.get("net_total_return", 0.0))
                drawdown = float(candidate_trade.get("max_drawdown", -1.0))
                score = (
                    int(trades >= 30),
                    int(win_rate >= 0.51),
                    int(net_return > 0.0),
                    int(isinstance(pf, (int, float)) and float(pf) >= 1.20),
                    int(drawdown >= -0.20),
                    1 if passed_inner else 0,
                    net_return,
                    float(pf or 0.0),
                    win_rate,
                    trades,
                )
                threshold_candidates.append((score, float(candidate_threshold)))
            entry_confidence_threshold = max(threshold_candidates, key=lambda item: item[0])[1]
            for fold_number, adjusted in enumerate(adjusted_fold_probabilities):
                start, end = int(fold_edges[fold_number]), int(fold_edges[fold_number + 1])
                fold_predicted = class_order[np.argmax(adjusted, axis=1)]
                fold_metrics[fold_number].update({
                    "accuracy": float(accuracy_score(fold_y[fold_number], fold_predicted)),
                    "balanced_accuracy": float(balanced_accuracy_score(fold_y[fold_number], fold_predicted)),
                    "log_loss": float(log_loss(fold_y[fold_number], adjusted, labels=class_order)),
                    "oof_trading": _oof_trade_metrics(
                        candles, indices[start:end], adjusted, horizon,
                        float(fee_bps_per_side), float(slippage_bps_per_side),
                        cost_aware_threshold, stop_loss_atr,
                        np.asarray(regimes)[np.asarray(indices[start:end], dtype=int)],
                        max_index=int(indices[end - 1]),
                        confidence_threshold=entry_confidence_threshold,
                        target_atr=target_atr,
                    ),
                })
            trading = _oof_trade_metrics(
                candles, fold_indices[selection_start:selection_end],
                adjusted_fold_probabilities[2], horizon,
                float(fee_bps_per_side), float(slippage_bps_per_side),
                cost_aware_threshold, stop_loss_atr,
                fold_regimes[selection_start:selection_end],
                max_index=inner_max_index,
                confidence_threshold=entry_confidence_threshold,
                target_atr=target_atr,
            )
            reports[name] = {
                "oof_trading": trading,
                "accuracy": float(accuracy_score(observed_y, predicted)),
                "balanced_accuracy": float(balanced_accuracy_score(observed_y, predicted)),
                "log_loss": float(log_loss(observed_y, observed_probabilities, labels=class_order)),
                "temperature": float(temperature),
                "class_bias": list(class_bias),
                "platt_calibration_applied": bool(platt_calibrators),
                "entry_confidence_threshold": float(entry_confidence_threshold),
                "test_samples": int(len(observed_y)),
                "trained_classes": [CLASS_NAMES[int(c)] for c in class_order],
                "validation_folds": 4,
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
            fold_probability_cache[name] = adjusted_fold_probabilities[3]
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
            "validation": {"method": "three_stage_expanding_walk_forward_with_two_inner_folds_and_untouched_final_holdout", "folds": 4},
            "decision": "WAIT",
        }

    # Folds 1-2 are inner selection data; fold 3 is the later untouched approval holdout.
    def aggregate_inner_trading(model_name):
        # Fold 1 trains calibration; only fold 2 is eligible for model selection.
        inner = [reports[model_name]["fold_metrics"][2]["oof_trading"]]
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
        # Fold 1 trains calibration; only fold 2 is eligible for model selection.
        inner_by_fold = [
            reports[model_name]["fold_metrics"][2]["oof_trading"].get("by_regime", {})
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
        has_minimum_activity = int(trade.get("trades", 0)) >= 10
        return (
            1 if has_minimum_activity else 0,
            float(trade.get("net_total_return", 0.0)),
            float(trade.get("profit_factor") or 0.0),
            float(reports[model_name]["fold_metrics"][2]["balanced_accuracy"]),
        )
    winner = max(fitted, key=inner_trading_score)
    final_model = _models()[winner]
    final_model.fit(x, y)
    winner_report = reports[winner]
    final_model.arslan_class_bias_ = list(winner_report.get("class_bias", [1.0, 1.0, 1.0]))
    final_model.arslan_platt_calibrators_ = platt_calibrator_cache.get(winner)
    final_model.arslan_temperature_ = float(winner_report.get("temperature", 1.0))
    final_model.arslan_confidence_threshold_ = float(winner_report.get("entry_confidence_threshold", ENTRY_CONFIDENCE_THRESHOLD))
    inner_regime_stats = aggregate_inner_regimes(winner)
    selected_regimes = [
        name for name, stats in inner_regime_stats.items()
        if int(stats.get("trades", 0)) >= 10
        and float(stats.get("win_rate") or 0.0) >= 0.55
        and float(stats.get("net_total_return", 0.0)) > 0.0
        and isinstance(stats.get("profit_factor"), (int, float))
        and float(stats["profit_factor"]) >= 1.20
    ]
    if not regime_filter:
        selected_regimes = []
    if selected_regimes:
        holdout_start, holdout_end = int(fold_edges[3]), int(fold_edges[4])
        winner_report["fold_metrics"][3]["oof_trading"] = _oof_trade_metrics(
            candles, indices[holdout_start:holdout_end],
            fold_probability_cache[winner],
            horizon, float(fee_bps_per_side), float(slippage_bps_per_side),
            cost_aware_threshold, stop_loss_atr,
            np.asarray(regimes)[np.asarray(indices[holdout_start:holdout_end], dtype=int)], selected_regimes,
            max_index=int(indices[holdout_end - 1]),
            confidence_threshold=float(winner_report.get("entry_confidence_threshold", ENTRY_CONFIDENCE_THRESHOLD)),
            target_atr=float(target_atr),
        )
    outer_holdout = winner_report["fold_metrics"][3]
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
        holdout = reports[model_name]["fold_metrics"][3]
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
        "selection_method": "fold_3_net_trading_return_then_untouched_fold_4_holdout",
        "selection_folds": [1, 2, 3],
        "approval_fold": 4,
        "selected_regimes": selected_regimes or list(REGIME_NAMES),
        "temperature": float(winner_report.get("temperature", 1.0)),
        "class_bias": list(winner_report.get("class_bias", [1.0, 1.0, 1.0])),
        "platt_calibration_applied": bool(winner_report.get("platt_calibration_applied")),
        "entry_confidence_threshold": float(winner_report.get("entry_confidence_threshold", ENTRY_CONFIDENCE_THRESHOLD)),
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
        fingerprint_rows = np.asarray([
            [float(c["timestamp"]), float(c["open"]), float(c["high"]),
             float(c["low"]), float(c["close"]), float(c["volume"])]
            for c in candles
        ], dtype=np.float64)
        artifact_metadata = {
            "schema_version": 2,
            "symbol": str(normalized_symbol),
            "timeframe": str(timeframe),
            "provider": str(provider).strip().lower(),
            "horizon_candles": int(horizon),
            "feature_names": list(FEATURE_NAMES),
            "training_data_fingerprint": hashlib.sha256(fingerprint_rows.tobytes()).hexdigest(),
        }
        # The provider is part of the persisted model identity. A model trained
        # on one exchange must never be silently reused on another exchange.
        final_model.arslan_artifact_metadata_ = artifact_metadata
        joblib.dump(final_model, target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        artifact = {
            "path": str(target), "sha256": digest,
            "role": "research_candidate_not_live_approved",
            "metadata": artifact_metadata,
        }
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
    e200 = _ema_last(close[:i+1], 200)
    e200_prev = _ema_last(close[:i-23], 200)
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
        ret(96), ret(192), ret(384),
        float((e50-e200)/close[i]),
        float(e200/e200_prev-1.0),
        float(np.std(np.diff(np.log(close[i-13:i+1]))) /
              (np.std(np.diff(np.log(close[i-47:i+1]))) + 1e-12)),
]])
    proba = final_model.predict_proba(latest_row)[0]
    model_classes = final_model.named_steps["model"].classes_
    proba = _apply_class_bias(np.asarray([proba]), winner_report.get("class_bias", [1.0, 1.0, 1.0]))[0]
    if platt_calibrator_cache.get(winner):
        proba = _apply_platt_calibrators(np.asarray([proba]), platt_calibrator_cache[winner])[0]
    proba = _apply_temperature(np.asarray([proba]), float(winner_report.get("temperature", 1.0)))[0]
    probabilities = {CLASS_NAMES[int(c)]: float(p) for c,p in zip(model_classes,proba)}
    direction = max(probabilities, key=probabilities.get)
    confidence = probabilities[direction]
    regime_eligible = not selected_regimes or latest_regime in selected_regimes
    decision = direction.upper() if gate_passed and regime_eligible and confidence >= float(winner_report.get("entry_confidence_threshold", ENTRY_CONFIDENCE_THRESHOLD)) and direction != "neutral" else "WAIT"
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
            "stop_loss_atr": float(stop_loss_atr),
            "target_atr": float(target_atr),
            "label_method": "first_touch_configured_asymmetric_ATR_barriers_with_conservative_same_candle_tie",
            "expiry_fallback": "cost_adjusted_close_return",
        },
        "validation": {
            "method": "four_stage_expanding_walk_forward_with_calibration_folds_model_selection_fold_and_untouched_final_holdout",
            "folds": 4,
            "selection_folds": [1, 2, 3],
            "approval_fold": 4,
            "fold_details": fold_details.get(winner, []),
            "test_samples": int(winner_report["fold_metrics"][3]["test_samples"]),
            "no_random_shuffle": True,
            "model_selection": "fold_3_net_trading_return_then_untouched_fold_4_holdout",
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
        "confidence_threshold": float(winner_report.get("entry_confidence_threshold", ENTRY_CONFIDENCE_THRESHOLD)),
        "confidence_tier": confidence_tier,
        "confidence_thresholds": {
            "entry_minimum": float(winner_report.get("entry_confidence_threshold", ENTRY_CONFIDENCE_THRESHOLD)),
            "bold_strictly_above": BOLD_CONFIDENCE_THRESHOLD,
        },
        "decision": decision,
        "warning": "Research-only model. Labels use a neutral band no smaller than estimated round-trip fees and slippage plus a safety buffer. The gate also requires at least 30 non-overlapping OOF paper trades, a net win rate of at least 51%, and positive compounded net return; spread and market impact may differ. No orders are placed.",
        "feature_names": list(FEATURE_NAMES),
    }


def is_compatible_artifact(
    artifact_path: str,
    expected_provider: str | None = None,
    expected_symbol: str | None = None,
    expected_timeframe: str | None = None,
) -> bool:
    """Validate feature schema and the market/provider identity of a saved candidate."""
    try:
        model = joblib.load(artifact_path)
        imputer = model.named_steps.get("imputer") if hasattr(model, "named_steps") else None
        fitted_features = len(imputer.statistics_) if imputer is not None and hasattr(imputer, "statistics_") else None
        metadata = getattr(model, "arslan_artifact_metadata_", None)
        if fitted_features != len(FEATURE_NAMES) or not isinstance(metadata, dict):
            return False
        if metadata.get("schema_version") != 2 or metadata.get("feature_names") != list(FEATURE_NAMES):
            return False
        if metadata.get("provider") not in ("binance", "nobitex") or not metadata.get("training_data_fingerprint"):
            return False
        if expected_provider and metadata.get("provider") != str(expected_provider).lower():
            return False
        if expected_symbol and metadata.get("symbol") != str(expected_symbol).upper():
            return False
        if expected_timeframe and metadata.get("timeframe") != str(expected_timeframe):
            return False
        return True
    except Exception:
        return False


def predict_from_artifact(
    candles: list[dict[str, Any]],
    artifact_path: str,
    expected_provider: str | None = None,
    expected_symbol: str | None = None,
    expected_timeframe: str | None = None,
) -> dict[str, Any]:
    """Predict only when the saved candidate matches the selected market-data source."""
    if len(candles) < 400:
        return {"status": "insufficient_history", "decision": "WAIT"}
    model = joblib.load(artifact_path)
    metadata = getattr(model, "arslan_artifact_metadata_", None)
    if not isinstance(metadata, dict) or metadata.get("schema_version") != 2:
        return {"status": "incompatible_artifact", "decision": "WAIT"}
    if metadata.get("feature_names") != list(FEATURE_NAMES):
        return {"status": "incompatible_artifact", "decision": "WAIT"}
    if metadata.get("provider") not in ("binance", "nobitex") or not metadata.get("training_data_fingerprint"):
        return {"status": "incompatible_artifact", "decision": "WAIT"}
    if expected_provider and metadata.get("provider") != str(expected_provider).lower():
        return {"status": "provider_mismatch", "decision": "WAIT",
                "artifact_provider": metadata.get("provider"), "selected_provider": expected_provider}
    if expected_symbol and metadata.get("symbol") != str(expected_symbol).upper():
        return {"status": "symbol_mismatch", "decision": "WAIT"}
    if expected_timeframe and metadata.get("timeframe") != str(expected_timeframe):
        return {"status": "timeframe_mismatch", "decision": "WAIT"}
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
    e200 = _ema_last(close[:i+1], 200)
    e200_prev = _ema_last(close[:i-23], 200)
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
        ret(96), ret(192), ret(384),
        float((e50-e200)/close[i]),
        float(e200/e200_prev-1.0),
        float(np.std(np.diff(np.log(close[i-13:i+1]))) /
              (np.std(np.diff(np.log(close[i-47:i+1]))) + 1e-12)),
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
    probabilities_array = _apply_class_bias(
        np.asarray([probabilities_array]), getattr(model, "arslan_class_bias_", [1.0, 1.0, 1.0])
    )[0]
    platt_calibrators = getattr(model, "arslan_platt_calibrators_", None)
    if platt_calibrators:
        probabilities_array = _apply_platt_calibrators(np.asarray([probabilities_array]), platt_calibrators)[0]
    probabilities_array = _apply_temperature(
        np.asarray([probabilities_array]), float(getattr(model, "arslan_temperature_", 1.0))
    )[0]
    probabilities = {CLASS_NAMES[int(c)]: float(p) for c, p in zip(classes, probabilities_array)}
    direction = max(probabilities, key=probabilities.get)
    confidence = probabilities[direction]
    confidence_threshold = float(getattr(model, "arslan_confidence_threshold_", ENTRY_CONFIDENCE_THRESHOLD))
    decision = direction.upper() if direction != "neutral" and confidence >= confidence_threshold else "WAIT"
    return {
        "status": "loaded_validated_artifact",
        "horizon_candles": int(re.search(r"_h(\d+)_", Path(artifact_path).name).group(1)) if re.search(r"_h(\d+)_", Path(artifact_path).name) else 3,
        "decision": decision,
        "predicted_class": direction,
        "confidence": confidence,
        "confidence_percent": round(confidence * 100.0, 2),
        "confidence_threshold": confidence_threshold,
        "confidence_tier": "BOLD" if decision != "WAIT" and confidence > BOLD_CONFIDENCE_THRESHOLD else ("STANDARD" if decision != "WAIT" else "NO_SIGNAL"),
        "probabilities": probabilities,
        "market_regime": regime,
        "provider": metadata.get("provider"),
        "symbol": metadata.get("symbol"),
        "timeframe": metadata.get("timeframe"),
        "artifact": str(artifact_path),
    }
