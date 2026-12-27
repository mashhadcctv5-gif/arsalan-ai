# ARSLAN PLUS — Adaptive AI Trading Architecture

Status: implementation specification for the isolated `arslan-plus` branch.
The production ARSLAN application is out of scope and must never be modified by this work.
No live order execution is enabled by this specification.

## 1. Indicator and market-feature library

Implement features as causal, timestamp-aligned calculations (each row may use only data available at that candle close):

- Trend: SMA/EMA 20, 50, 100, 200; EMA slopes and normalized distances; multi-timeframe trend alignment.
- Momentum: RSI(14), MACD(12,26,9), rate of change, stochastic, Williams %R, CCI.
- Trend strength: ADX(14), +DI/-DI, Aroon.
- Volatility/risk: ATR(14), realized volatility, Bollinger Bands and bandwidth, Keltner Channels, Donchian Channels, volatility percentile.
- Volume/flow: relative volume, OBV, VWAP (where volume semantics support it), volume trend and candle volume imbalance proxies.
- Structure/breakout: confirmed swing highs/lows, Donchian breakouts, range compression/expansion, support/resistance distance.
- Derivatives (only when a trustworthy source exists): open interest change, funding rate, basis and liquidation/long-short data. Missing derivatives data must be marked unavailable, never fabricated.
- Context: returns and volatility across 5m/15m/1h/4h/1d, market-session/time features where meaningful.

Indicator values are features, not independent votes. Avoid double-counting highly correlated indicators.

## 2. Diverse model engines

Use a model registry with independent evaluation and graceful fallback:

1. Regularized Logistic Regression — transparent baseline and probability reference.
2. Random Forest / Extra Trees — nonlinear interactions and robustness baseline.
3. Histogram Gradient Boosting — strong tabular nonlinear model using the existing scikit-learn stack.
4. Optional LightGBM / XGBoost / CatBoost adapters — enabled only when dependencies are installed and walk-forward results justify their operational cost.
5. Optional temporal neural model (TCN/LSTM) — experimental challenger only after sufficient multi-regime history is available; never a required runtime dependency.
6. Regime classifier — classifies trend-up, trend-down, range, high-volatility and transition states; its output selects policy, not trade direction by itself.

No single model is permanently declared the winner. Compare models on identical chronological folds and select by out-of-sample risk-adjusted performance and calibrated loss, not training accuracy.

## 3. Ensemble and confidence

- Combine only models that pass minimum out-of-sample quality checks.
- Use validation-only probability calibration (for example, sigmoid or isotonic when sample size supports it).
- Weight models using recent, strictly out-of-sample performance with capped weights; retain a simple baseline.
- Reduce confidence or return WAIT when model disagreement is high, data quality is poor, the regime is uncertain, or the signal is out of distribution.
- Preserve the existing entry threshold: 55% minimum. Mark valid signals strictly above 80% as BOLD. These are model-confidence thresholds, not guaranteed win probabilities.

## 4. Adaptive strategy policies

Regime-aware strategy candidates:

- Trend regime: EMA alignment + ADX confirmation; Donchian breakout or pullback entry; ATR-based stop and trailing exit.
- Range regime: mean-reversion candidate using Bollinger/Keltner location, RSI and confirmed support/resistance; disable when volatility expands or breakout risk rises.
- High-volatility regime: reduce risk budget, widen volatility-aware stops only within a hard maximum, and require stronger confirmation.
- Transition/uncertain regime: WAIT or reduce exposure; do not force a trade.
- Derivatives context: use funding/open-interest/basis as crowding and risk filters, never as standalone direction signals.

The policy selector must be testable against each component strategy and a no-trade baseline. Strategy switching must use only information known at decision time.

## 5. Risk and execution simulation

- ATR- and volatility-based position sizing with hard per-trade and portfolio risk caps.
- Stops, targets and trailing logic evaluated using candle path assumptions that avoid optimistic fills.
- Include maker/taker fees, spread, slippage, funding and borrow costs where applicable.
- Prevent duplicate entries, excessive turnover and repeated same-direction exposure.
- Add kill-switches for stale data, provider disagreement, abnormal spreads, model drift and drawdown limits.
- Never send orders from research endpoints.

## 6. Training and validation lifecycle

- Build a versioned historical dataset with provider, symbol, timeframe, timestamps and data-quality metadata.
- Train on chronological data only. Use purged walk-forward folds with an embargo at least as long as the prediction horizon.
- Keep a final untouched holdout; do not use it for feature or hyperparameter selection.
- Tune hyperparameters only inside training folds (nested chronological validation).
- Evaluate net returns after costs, Sharpe/Sortino, max drawdown, Calmar, profit factor, expectancy, win rate, turnover, exposure, calibration/Brier score and performance by regime.
- Compare to buy-and-hold, simple trend, and no-trade baselines.
- Run ablation tests to measure whether each indicator family/model actually adds value.
- Retrain on a schedule and on drift triggers, but promote a new model only after it beats the incumbent on predeclared out-of-sample gates.
- Keep model artifacts, feature schema, training window, code revision and metrics versioned; support rollback.
- If history is insufficient or quality gates fail, retain incumbent or WAIT. Never train on future data or silently replace a good model.

## 7. Data-provider policy

Binance remains primary and Nobitex fallback, as currently configured. Validate timestamps, OHLCV integrity, gaps, duplicates, candle closure and symbol mapping before use. Do not splice incompatible provider histories without normalization and explicit source metadata. Derivatives feeds are optional and must expose source freshness.

## 8. Delivery gates

1. Implement indicator library and causal unit tests.
2. Implement model registry, ensemble, calibration and regime classifier.
3. Implement policy/risk engine in research-only mode.
4. Build a reproducible 90-day 15m benchmark plus longer multi-regime validation.
5. Run ablations and stress tests with realistic costs.
6. Deploy only to ARSLAN PLUS development after tests; verify health and endpoint behavior.
7. Do not connect live execution or alter the original ARSLAN application.

A strategy or model is not called "best" until it wins a pre-registered comparison on unseen data after realistic costs and remains acceptable across more than one market regime.
