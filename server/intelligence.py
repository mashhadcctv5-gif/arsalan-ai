import numpy as np
import pandas as pd


class ArsalanIntelligence:

    def __init__(self):
        self.version = "1.0.0"

    def analyze(self, candles):

        try:
            if not candles or len(candles) < 50:
                return {
                    "status": "WAIT",
                    "reason": "Insufficient market data"
                }

            df = pd.DataFrame(
                candles,
                columns=[
                    "time",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume"
                ]
            )

            for column in [
                "open", "high", "low", "close", "volume"
            ]:
                df[column] = pd.to_numeric(
                    df[column], errors="coerce"
                )

            df = df.dropna()

            if len(df) < 50:
                return {
                    "status": "WAIT",
                    "reason": "Invalid market data"
                }

            close = df["close"]

            # EMA
            df["EMA20"] = close.ewm(
                span=20, adjust=False
            ).mean()

            df["EMA50"] = close.ewm(
                span=50, adjust=False
            ).mean()

            # RSI
            delta = close.diff()

            gain = delta.clip(lower=0)
            loss = -delta.clip(upper=0)

            avg_gain = gain.ewm(
                alpha=1 / 14,
                adjust=False
            ).mean()

            avg_loss = loss.ewm(
                alpha=1 / 14,
                adjust=False
            ).mean()

            rs = avg_gain / avg_loss.replace(0, np.nan)

            df["RSI"] = 100 - (
                100 / (1 + rs)
            )

            # MACD
            ema12 = close.ewm(
                span=12, adjust=False
            ).mean()

            ema26 = close.ewm(
                span=26, adjust=False
            ).mean()

            df["MACD"] = ema12 - ema26

            df["MACD_SIGNAL"] = df["MACD"].ewm(
                span=9, adjust=False
            ).mean()

            # ATR
            previous_close = close.shift(1)

            tr = pd.concat(
                [
                    df["high"] - df["low"],
                    (df["high"] - previous_close).abs(),
                    (df["low"] - previous_close).abs()
                ],
                axis=1
            ).max(axis=1)

            df["ATR"] = tr.ewm(
                alpha=1 / 14,
                adjust=False
            ).mean()

            latest = df.iloc[-1]

            price = float(latest["close"])
            ema20 = float(latest["EMA20"])
            ema50 = float(latest["EMA50"])
            rsi = float(latest["RSI"])
            macd = float(latest["MACD"])
            macd_signal = float(latest["MACD_SIGNAL"])
            atr = float(latest["ATR"])

            if not all(np.isfinite(v) for v in [
                price, ema20, ema50,
                rsi, macd, macd_signal, atr
            ]):
                return {
                    "status": "WAIT",
                    "reason": "Indicator calculation incomplete"
                }

            # Signal Engine
            buy_score = 0
            sell_score = 0

            if ema20 > ema50:
                buy_score += 1
            else:
                sell_score += 1

            if rsi < 30:
                buy_score += 2
            elif rsi > 70:
                sell_score += 2
            elif rsi > 50:
                buy_score += 1
            else:
                sell_score += 1

            if macd > macd_signal:
                buy_score += 1
            else:
                sell_score += 1

            # Final Decision
            if buy_score >= 3 and buy_score > sell_score:
                signal = "LONG"

            elif sell_score >= 3 and sell_score > buy_score:
                signal = "SHORT"

            else:
                signal = "WAIT"

            # Risk Management
            stop_loss = None
            take_profit = None

            if signal == "LONG":
                stop_loss = price - (atr * 1.5)
                take_profit = price + (atr * 3)

            elif signal == "SHORT":
                stop_loss = price + (atr * 1.5)
                take_profit = price - (atr * 3)

            return {
                "status": signal,
                "price": round(price, 8),
                "indicators": {
                    "RSI": round(rsi, 2),
                    "EMA20": round(ema20, 8),
                    "EMA50": round(ema50, 8),
                    "MACD": round(macd, 8),
                    "MACD_SIGNAL": round(macd_signal, 8),
                    "ATR": round(atr, 8)
                },
                "scores": {
                    "buy": buy_score,
                    "sell": sell_score
                },
                "risk_management": {
                    "stop_loss": (
                        round(stop_loss, 8)
                        if stop_loss is not None else None
                    ),
                    "take_profit": (
                        round(take_profit, 8)
                        if take_profit is not None else None
                    )
                },
                "engine_version": self.version
            }

        except Exception as error:

            return {
                "status": "ERROR",
                "reason": str(error)
            }


arsalan_ai = ArsalanIntelligence()
