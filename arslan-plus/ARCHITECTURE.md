# ARSLAN PLUS — Architecture

## Data plane
Market adapters -> normalization -> OHLCV validation -> immutable candle store.
Primary: Binance. Fallback: Nobitex. Every candle records provider, fetch time, exchange time and quality flags. Never silently mix incompatible markets.

## Intelligence plane
1. Indicators/features: returns, EMA structure, RSI, MACD, ATR, Bollinger bandwidth, volume/OBV, VWAP where volume semantics permit.
2. Market regime: trend/range/high-volatility/transition classifier.
3. Market structure: swing points, BOS/CHoCH and liquidity levels with confirmed-candle semantics.
4. Predictive models: baseline logistic/RandomForest/HistGradientBoosting, then LightGBM/XGBoost challengers. Time-ordered walk-forward validation only.
5. Calibration: calibrated probabilities, Brier score, log loss and reliability curves.
6. Decision/risk: expected value after fees/slippage, risk/reward, ATR-aware invalidation; abstain (WAIT) when confidence or data quality is inadequate.

## Safety and evaluation
- No random train/test split for time series.
- Purge/embargo overlapping label horizons.
- Fit scalers, feature selection and calibration on training folds only.
- Include fees, spread, slippage, latency and funding where relevant.
- Report per-asset and per-timeframe results, drawdown, turnover, expectancy, precision/recall and calibration.
- Paper trading before any live execution.
- No live order execution in this project at this stage.

## Isolation
Git branch: `arslan-plus`; all new source lives under `arslan-plus/`.
Railway project: `ARSLAN-PLUS`, environment: `development`.
The existing ARSLAN production project and `main` branch are not targets for this work.
