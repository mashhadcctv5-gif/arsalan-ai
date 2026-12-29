from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_DB_LOCK = threading.Lock()


def _db_path() -> Path:
    root = Path(os.getenv("ARSLAN_DATA_DIR", "/data"))
    root.mkdir(parents=True, exist_ok=True)
    return root / "learning_history.sqlite3"


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_db_path()), timeout=20)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS training_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            provider TEXT NOT NULL,
            candle_count INTEGER NOT NULL,
            status TEXT NOT NULL,
            selected_model TEXT,
            decision TEXT,
            confidence REAL,
            best_log_loss REAL,
            best_balanced_accuracy REAL,
            report_json TEXT NOT NULL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_training_runs_created ON training_runs(created_at)")
    existing = {row[1] for row in conn.execute("PRAGMA table_info(signal_predictions)").fetchall()}
    if existing and "provider" not in existing:
        # Preserve historical rows but mark their source unknown. They must not
        # be settled against either exchange's candles after this migration.
        if "trade_return_net" not in existing:
            conn.execute("ALTER TABLE signal_predictions ADD COLUMN trade_return_net REAL")
        if "trade_win" not in existing:
            conn.execute("ALTER TABLE signal_predictions ADD COLUMN trade_win INTEGER")
        conn.execute("ALTER TABLE signal_predictions RENAME TO signal_predictions_legacy")
        existing = set()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS signal_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            provider TEXT NOT NULL DEFAULT 'unknown',
            candle_timestamp INTEGER NOT NULL,
            predicted_class TEXT NOT NULL,
            confidence REAL,
            reference_price REAL NOT NULL,
            horizon_candles INTEGER NOT NULL DEFAULT 3,
            settled INTEGER NOT NULL DEFAULT 0,
            settled_at TEXT,
            realized_return REAL,
            actual_class TEXT,
            correct INTEGER,
            trade_return_net REAL,
            trade_win INTEGER,
            UNIQUE(symbol, timeframe, provider, candle_timestamp)
        )
    """)
    legacy_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='signal_predictions_legacy'"
    ).fetchone()
    if legacy_exists:
        conn.execute("""
            INSERT OR IGNORE INTO signal_predictions
            (id,symbol,timeframe,provider,candle_timestamp,predicted_class,confidence,
             reference_price,horizon_candles,settled,settled_at,realized_return,
             actual_class,correct,trade_return_net,trade_win)
            SELECT id,symbol,timeframe,'unknown',candle_timestamp,predicted_class,confidence,
                   reference_price,horizon_candles,settled,settled_at,realized_return,
                   actual_class,correct,trade_return_net,trade_win
            FROM signal_predictions_legacy
        """)
        conn.execute("DROP TABLE signal_predictions_legacy")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_signal_predictions_pending ON signal_predictions(provider, settled, symbol, candle_timestamp)")
    conn.commit()
    return conn


def record_training_run(
    symbol: str, timeframe: str, provider: str, candle_count: int,
    report: dict[str, Any],
) -> dict[str, Any]:
    models = report.get("models") or {}
    gate_diagnostics = (report.get("model_gate") or {}).get("classification_diagnostics") or {}
    valid = [m for m in models.values() if isinstance(m, dict) and isinstance(m.get("log_loss"), (int, float))]
    best = min(valid, key=lambda x: float(x["log_loss"])) if valid else {}
    row = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol,
        "timeframe": timeframe,
        "provider": provider,
        "candle_count": int(candle_count),
        "status": str(report.get("status", "unknown")),
        "selected_model": report.get("selected_model"),
        "decision": report.get("decision", "WAIT"),
        "confidence": report.get("confidence"),
        "best_log_loss": gate_diagnostics.get("log_loss", best.get("log_loss")),
        "best_balanced_accuracy": gate_diagnostics.get("balanced_accuracy", best.get("balanced_accuracy")),
        "model_artifact": report.get("model_artifact"),
        "model_gate": report.get("model_gate"),
        "model_evaluations": models,
        "report": report,
    }
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """INSERT INTO training_runs
                (created_at,symbol,timeframe,provider,candle_count,status,selected_model,
                 decision,confidence,best_log_loss,best_balanced_accuracy,report_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (row["created_at"], symbol, timeframe, provider, int(candle_count),
                 row["status"], row["selected_model"], row["decision"], row["confidence"],
                 row["best_log_loss"], row["best_balanced_accuracy"],
                 json.dumps(report, separators=(",", ":"), allow_nan=False)),
            )
            conn.commit()
        finally:
            conn.close()
    return {k: v for k, v in row.items() if k != "report"}


def learning_status(limit: int = 20) -> dict[str, Any]:
    with _DB_LOCK:
        conn = _connect()
        try:
            count = conn.execute("SELECT COUNT(*) FROM training_runs").fetchone()[0]
            rows = conn.execute(
                """SELECT id,created_at,symbol,timeframe,provider,candle_count,status,
                   selected_model,decision,confidence,best_log_loss,best_balanced_accuracy,report_json
                   FROM training_runs ORDER BY id DESC LIMIT ?""",
                (max(1, min(int(limit), 100)),),
            ).fetchall()
        finally:
            conn.close()
    fields = ("id","created_at","symbol","timeframe","provider","candle_count","status",
              "selected_model","decision","confidence","best_log_loss","best_balanced_accuracy")
    recent_runs = []
    for row in rows:
        item = dict(zip(fields, row[:-1]))
        try:
            report = json.loads(row[-1]) if row[-1] else {}
        except (TypeError, ValueError):
            report = {}
        gate = report.get("model_gate") if isinstance(report, dict) else None
        item["model_gate"] = gate
        recent_runs.append(item)
    return {
        "storage": "persistent_sqlite",
        "database": str(_db_path()),
        "total_training_runs": int(count),
        "recent_runs": recent_runs,
        "signal_outcomes": signal_learning_summary(),
        "training_policy": {
            "automatic_interval_seconds": 900,
            "training_window_days": 520,
            "minimum_confidence_for_signal": 0.55,
            "bold_confidence_strictly_above": 0.80,
            "validation": "three_stage_expanding_walk_forward_with_two_inner_folds_and_untouched_final_holdout",
            "live_orders": False,
        },
        "note": "This registry stores training/evaluation history. A run is not promoted to live execution; each report remains research-only.",
    }


def record_signal_prediction(symbol: str, timeframe: str, candle_timestamp: int,
                             predicted_class: str, confidence: float | None,
                             reference_price: float, horizon_candles: int = 3,
                             provider: str = "unknown") -> None:
    if predicted_class not in ("up", "down", "neutral") or reference_price <= 0:
        return
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """INSERT OR IGNORE INTO signal_predictions
                (symbol,timeframe,provider,candle_timestamp,predicted_class,confidence,reference_price,horizon_candles)
                VALUES (?,?,?,?,?,?,?,?)""",
                (symbol, timeframe, str(provider).lower(), int(candle_timestamp), predicted_class, confidence,
                 float(reference_price), int(horizon_candles)),
            )
            conn.commit()
        finally:
            conn.close()


def settle_signal_predictions(symbol: str, timeframe: str,
                              candles: list[dict[str, Any]],
                              neutral_threshold: float = 0.002,
                              provider: str = "unknown") -> dict[str, int]:
    by_time = {int(c["timestamp"]): c for c in candles}
    if not by_time:
        return {"settled": 0, "pending": 0}
    ordered_times = sorted(by_time)
    interval = (ordered_times[1] - ordered_times[0]) if len(ordered_times) > 1 else 900_000
    latest_ts = ordered_times[-1]
    settled = 0
    with _DB_LOCK:
        conn = _connect()
        try:
            rows = conn.execute(
                """SELECT id,candle_timestamp,predicted_class,reference_price,horizon_candles
                   FROM signal_predictions WHERE symbol=? AND timeframe=? AND provider=? AND settled=0""",
                (symbol, timeframe, str(provider).lower()),
            ).fetchall()
            for row_id, ts, predicted, reference, horizon in rows:
                entry_ts = int(ts) + interval
                target_ts = int(ts) + int(horizon) * interval
                if latest_ts < target_ts:
                    continue
                entry_ts = min((t for t in ordered_times if t >= entry_ts), default=None)
                future_ts = min((t for t in ordered_times if t >= target_ts), default=None)
                if entry_ts is None or future_ts is None:
                    continue
                # Match the walk-forward execution assumption: signal at close,
                # enter at the next candle open, and exit at horizon close.
                entry_price = float(by_time[entry_ts]["open"])
                exit_price = float(by_time[future_ts]["close"])
                if entry_price <= 0 or exit_price <= 0:
                    continue
                realized = exit_price / entry_price - 1.0
                actual = "up" if realized > neutral_threshold else ("down" if realized < -neutral_threshold else "neutral")
                # Directional paper-trade result after estimated round-trip costs.
                if predicted in ("up", "down"):
                    direction = 1.0 if predicted == "up" else -1.0
                    slippage_bps = 3.0 if symbol == "BTCUSDT" else 5.0
                    round_trip_cost = 2.0 * (5.0 + slippage_bps) / 10_000.0
                    trade_return_net = direction * realized - round_trip_cost
                    trade_win = int(trade_return_net > 0.0)
                else:
                    trade_return_net = None
                    trade_win = None
                conn.execute(
                    """UPDATE signal_predictions SET settled=1,settled_at=?,realized_return=?,
                       actual_class=?,correct=?,trade_return_net=?,trade_win=? WHERE id=?""",
                    (datetime.now(timezone.utc).isoformat(), realized, actual,
                     int(actual == predicted), trade_return_net, trade_win, row_id),
                )
                settled += 1
            pending = conn.execute(
                "SELECT COUNT(*) FROM signal_predictions WHERE symbol=? AND timeframe=? AND provider=? AND settled=0",
                (symbol, timeframe, str(provider).lower()),
            ).fetchone()[0]
            conn.commit()
        finally:
            conn.close()
    return {"settled": settled, "pending": int(pending)}


def signal_learning_summary() -> dict[str, Any]:
    with _DB_LOCK:
        conn = _connect()
        try:
            total, settled, correct = conn.execute(
                "SELECT COUNT(*),COALESCE(SUM(settled),0),COALESCE(SUM(CASE WHEN correct=1 THEN 1 ELSE 0 END),0) FROM signal_predictions"
            ).fetchone()
            trade_total, trade_wins, avg_net_return = conn.execute(
                """SELECT COUNT(trade_win),COALESCE(SUM(CASE WHEN trade_win=1 THEN 1 ELSE 0 END),0),
                   AVG(trade_return_net) FROM signal_predictions WHERE settled=1 AND trade_win IS NOT NULL"""
            ).fetchone()
            provider_rows = conn.execute(
                """SELECT provider,COUNT(*),COALESCE(SUM(settled),0),
                   COUNT(trade_win),COALESCE(SUM(CASE WHEN trade_win=1 THEN 1 ELSE 0 END),0),
                   AVG(trade_return_net)
                   FROM signal_predictions GROUP BY provider ORDER BY provider"""
            ).fetchall()
            rows = conn.execute(
                """SELECT symbol,COUNT(*),COALESCE(SUM(settled),0),
                   COALESCE(SUM(CASE WHEN correct=1 THEN 1 ELSE 0 END),0),
                   COUNT(trade_win),COALESCE(SUM(CASE WHEN trade_win=1 THEN 1 ELSE 0 END),0),
                   AVG(trade_return_net)
                   FROM signal_predictions GROUP BY symbol ORDER BY symbol"""
            ).fetchall()
        finally:
            conn.close()
    return {
        "tracked_predictions": int(total), "settled_predictions": int(settled),
        "pending_predictions": int(total-settled),
        "observed_accuracy": (float(correct)/int(settled)) if settled else None,
        "paper_trade_signals": int(trade_total),
        "paper_trade_wins": int(trade_wins),
        "paper_trade_win_rate": (float(trade_wins)/int(trade_total)) if trade_total else None,
        "average_net_trade_return": float(avg_net_return) if avg_net_return is not None else None,
        "by_provider": [
            {"provider": provider, "tracked_predictions": int(n), "settled_predictions": int(done),
             "paper_trade_signals": int(trades), "paper_trade_wins": int(wins),
             "paper_trade_win_rate": (float(wins)/int(trades)) if trades else None,
             "average_net_trade_return": float(avg) if avg is not None else None}
            for provider,n,done,trades,wins,avg in provider_rows
        ],
        "by_symbol": [
            {"symbol": s, "tracked": int(n), "settled": int(done),
             "correct": int(ok), "accuracy": (float(ok)/int(done)) if done else None,
             "paper_trade_signals": int(trades), "paper_trade_wins": int(wins),
             "paper_trade_win_rate": (float(wins)/int(trades)) if trades else None,
             "average_net_trade_return": float(avg) if avg is not None else None}
            for s,n,done,ok,trades,wins,avg in rows
        ],
        "accuracy_note": "Class accuracy and directional paper-trade performance are reported separately. Paper-trade returns include estimated round-trip fees and slippage; these are simulations, not fills or guarantees."
    }
