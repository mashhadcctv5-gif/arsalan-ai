import asyncio
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app import main
from app import learning_engine
from app.ml_engine import (
    FEATURE_NAMES,
    is_compatible_artifact,
    predict_from_artifact,
)


class ProviderIsolationTests(unittest.TestCase):
    def test_artifact_is_bound_to_provider_symbol_and_timeframe(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.joblib"
            x = np.arange(80 * len(FEATURE_NAMES), dtype=float).reshape(80, len(FEATURE_NAMES))
            y = np.asarray([0, 1] * 40)
            model = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", LogisticRegression(max_iter=100)),
            ])
            model.fit(x, y)
            model.arslan_artifact_metadata_ = {
                "schema_version": 2,
                "symbol": "BTCUSDT",
                "timeframe": "15m",
                "provider": "binance",
                "horizon_candles": 3,
                "feature_names": list(FEATURE_NAMES),
                "training_data_fingerprint": "test-fingerprint",
            }
            joblib.dump(model, path)

            self.assertTrue(is_compatible_artifact(
                str(path), expected_provider="binance",
                expected_symbol="BTCUSDT", expected_timeframe="15m",
            ))
            self.assertFalse(is_compatible_artifact(
                str(path), expected_provider="nobitex",
                expected_symbol="BTCUSDT", expected_timeframe="15m",
            ))

            candles = [
                {"timestamp": i * 900_000, "open": 100+i, "high": 102+i,
                 "low": 99+i, "close": 101+i, "volume": 10+i}
                for i in range(400)
            ]
            prediction = predict_from_artifact(
                candles, str(path), expected_provider="nobitex",
                expected_symbol="BTCUSDT", expected_timeframe="15m",
            )
            self.assertEqual(prediction["status"], "provider_mismatch")
            self.assertEqual(prediction["decision"], "WAIT")

    def test_signal_history_is_separated_by_provider(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"ARSLAN_DATA_DIR": directory}
        ):
            timestamp = 1_800_000_000_000
            candles = [
                {"timestamp": timestamp, "open": 100, "high": 101, "low": 99, "close": 100, "volume": 10},
                {"timestamp": timestamp + 900_000, "open": 100, "high": 103, "low": 99, "close": 102, "volume": 11},
            ]
            for provider in ("binance", "nobitex"):
                learning_engine.record_signal_prediction(
                    "BTCUSDT", "15m", timestamp, "up", 0.8, 100,
                    horizon_candles=1, provider=provider,
                )

            settled = learning_engine.settle_signal_predictions(
                "BTCUSDT", "15m", candles, provider="binance"
            )
            self.assertEqual(settled["settled"], 1)
            self.assertEqual(settled["pending"], 0)

            other = learning_engine.settle_signal_predictions(
                "BTCUSDT", "15m", candles, provider="nobitex"
            )
            self.assertEqual(other["settled"], 1)
            summary = learning_engine.signal_learning_summary()
            self.assertEqual(
                {row["provider"]: row["tracked_predictions"] for row in summary["by_provider"]},
                {"binance": 1, "nobitex": 1},
            )

    def test_old_signal_database_migrates_as_unknown_provider(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"ARSLAN_DATA_DIR": directory}
        ):
            db_path = Path(directory) / "learning_history.sqlite3"
            conn = sqlite3.connect(db_path)
            conn.execute("""
                CREATE TABLE signal_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL, timeframe TEXT NOT NULL, candle_timestamp INTEGER NOT NULL,
                    predicted_class TEXT NOT NULL, confidence REAL, reference_price REAL NOT NULL,
                    horizon_candles INTEGER NOT NULL DEFAULT 3, settled INTEGER NOT NULL DEFAULT 0,
                    settled_at TEXT, realized_return REAL, actual_class TEXT, correct INTEGER,
                    UNIQUE(symbol, timeframe, candle_timestamp)
                )
            """)
            conn.execute(
                "INSERT INTO signal_predictions(symbol,timeframe,candle_timestamp,predicted_class,reference_price) VALUES(?,?,?,?,?)",
                ("BTCUSDT", "15m", 123, "up", 100.0),
            )
            conn.commit()
            conn.close()

            migrated = learning_engine._connect()
            try:
                row = migrated.execute(
                    "SELECT provider FROM signal_predictions WHERE symbol='BTCUSDT'"
                ).fetchone()
                self.assertEqual(row[0], "unknown")
            finally:
                migrated.close()

    def test_closed_candle_filter_and_weekly_boundary(self):
        now = datetime.now(timezone.utc)
        now_ms = int(now.timestamp() * 1000)
        current_open = main._current_candle_open_ms("15m", now_ms)
        rows = [
            {"timestamp": current_open - 900_000, "open": 100, "high": 102, "low": 99, "close": 101, "volume": 1},
            {"timestamp": current_open, "open": 101, "high": 103, "low": 100, "close": 102, "volume": 2},
        ]
        self.assertEqual(len(main._closed_candles(rows, "15m")), 1)

        weekly_open = main._current_candle_open_ms("1w", now_ms)
        monday = datetime.fromtimestamp(weekly_open / 1000, tz=timezone.utc)
        self.assertEqual(monday.weekday(), 0)
        self.assertEqual((monday.hour, monday.minute), (0, 0))

    def test_nobitex_history_pages_past_500_candle_limit(self):
        class FakeResponse:
            def __init__(self, payload):
                self.payload = payload

            def raise_for_status(self):
                return None

            def json(self):
                return self.payload

        class FakeClient:
            def __init__(self, *args, **kwargs):
                self.pages = []

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def get(self, url, params):
                page = int(params["page"])
                self.pages.append(page)
                start = (page - 1) * 500
                count = 500 if page == 1 else 100
                timestamps = [1_600_000_000 + (start + i) * 900 for i in range(count)]
                return FakeResponse({
                    "s": "ok", "t": timestamps,
                    "o": [100.0] * count, "h": [102.0] * count,
                    "l": [99.0] * count, "c": [101.0] * count,
                    "v": [10.0] * count,
                })

        fake_client = FakeClient()
        with patch.object(main.httpx, "AsyncClient", return_value=fake_client):
            candles = asyncio.run(main._nobitex("BTCUSDT", "15m", 600))
        self.assertEqual(len(candles), 600)
        self.assertEqual(fake_client.pages, [1, 2])

    def test_explicit_provider_selection_does_not_fallback_to_other_exchange(self):
        candles = [
            {"timestamp": 1_800_000_000_000, "open": 100, "high": 101, "low": 99, "close": 100, "volume": 1},
        ]

        async def fake_nobitex(symbol, timeframe, limit):
            return candles

        async def forbidden_binance(symbol, interval, limit):
            raise AssertionError("Binance must not be queried for explicit Nobitex mode")

        with patch.object(main, "_nobitex", fake_nobitex), patch.object(
            main, "_binance", forbidden_binance
        ):
            result = asyncio.run(main._get_market_data("BTCUSDT", "15m", 20, "nobitex"))
        self.assertEqual(result[2], "nobitex")
        self.assertEqual(result[1], candles)


if __name__ == "__main__":
    unittest.main()
