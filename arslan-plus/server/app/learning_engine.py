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
    conn.commit()
    return conn


def record_training_run(
    symbol: str, timeframe: str, provider: str, candle_count: int,
    report: dict[str, Any],
) -> dict[str, Any]:
    models = report.get("models") or {}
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
        "best_log_loss": best.get("log_loss"),
        "best_balanced_accuracy": best.get("balanced_accuracy"),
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
                   selected_model,decision,confidence,best_log_loss,best_balanced_accuracy
                   FROM training_runs ORDER BY id DESC LIMIT ?""",
                (max(1, min(int(limit), 100)),),
            ).fetchall()
        finally:
            conn.close()
    fields = ("id","created_at","symbol","timeframe","provider","candle_count","status",
              "selected_model","decision","confidence","best_log_loss","best_balanced_accuracy")
    return {
        "storage": "persistent_sqlite",
        "database": str(_db_path()),
        "total_training_runs": int(count),
        "recent_runs": [dict(zip(fields, row)) for row in rows],
        "training_policy": {
            "automatic_interval_hours": 6,
            "minimum_confidence_for_signal": 0.55,
            "bold_confidence_strictly_above": 0.80,
            "validation": "expanding_window_purged_walk_forward",
            "live_orders": False,
        },
        "note": "This registry stores training/evaluation history. A run is not promoted to live execution; each report remains research-only.",
    }
