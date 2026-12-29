package com.arsalan.ai

import android.annotation.SuppressLint
import android.app.Activity
import android.os.Bundle
import android.webkit.JavascriptInterface
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebView
import android.webkit.WebViewClient
import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private lateinit var web: WebView
    private val io = Executors.newFixedThreadPool(3)
    // Plus 3 uses only its own Railway development API. It never calls the
    // legacy ARSLAN production service, keeping older apps isolated.
    private val aiBase = "https://arslan-plus-api-development.up.railway.app"

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = android.graphics.Color.rgb(10, 15, 25)
        window.navigationBarColor = android.graphics.Color.rgb(10, 15, 25)
        web = WebView(this).apply {
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.allowFileAccess = true
            settings.allowContentAccess = true
            settings.loadsImagesAutomatically = true
            settings.defaultTextEncodingName = "UTF-8"
            addJavascriptInterface(Bridge(), "Arsalan")
            webChromeClient = WebChromeClient()
            webViewClient = object : WebViewClient() {
                override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
                    val u = request.url
                    return !(u.scheme == "file" && u.path?.startsWith("/android_asset/") == true)
                }
            }
        }
        setContentView(web)
        web.loadUrl("file:///android_asset/index.html")
    }

    inner class Bridge {
        @JavascriptInterface fun loadMarket(asset: String, timeframe: String) {
            io.execute {
                val result = try { loadMarketData(asset, timeframe) }
                catch (e: Exception) { JSONObject().put("error", e.message ?: "Market data unavailable") }
                result.put("_requested_asset", asset.uppercase())
                    .put("_requested_timeframe", timeframe)
                runOnUiThread {
                    if (::web.isInitialized && !isFinishing)
                        web.evaluateJavascript("window.onMarketData(${JSONObject.quote(result.toString())})", null)
                }
            }
        }

        @JavascriptInterface fun loadAI(asset: String, timeframe: String) {
            io.execute {
                val result = try { loadValidatedOnlineAI(asset, timeframe) }
                catch (e: Exception) { JSONObject().put("error", e.message ?: "Railway AI unavailable") }
                result.put("_requested_asset", asset.uppercase())
                    .put("_requested_timeframe", timeframe)
                runOnUiThread {
                    if (::web.isInitialized && !isFinishing)
                        web.evaluateJavascript("window.onAIData(${JSONObject.quote(result.toString())})", null)
                }
            }
        }
    }

    private fun intervalSeconds(tf: String): Long = when (tf) {
        "5m" -> 300L
        "15m" -> 900L
        "1h" -> 3600L
        "4h" -> 14400L
        "1d" -> 86400L
        "1w" -> 604800L
        else -> throw IllegalArgumentException("Unsupported timeframe")
    }

    private fun loadMarketData(asset: String, tf: String): JSONObject {
        val symbol = asset.uppercase() + "USDT"
        require(asset.uppercase() in setOf("BTC", "DOGE", "ZEC", "PEPE"))
        val seconds = intervalSeconds(tf)
        val now = System.currentTimeMillis()
        var primaryError = "Binance unavailable"
        val candles = JSONArray()
        for (host in listOf("https://data-api.binance.vision", "https://api.binance.com")) {
            try {
                val rows = JSONArray(get("$host/api/v3/klines?symbol=$symbol&interval=$tf&limit=502", 5000, 8000))
                val closed = mutableListOf<JSONObject>()
                for (i in 0 until rows.length()) {
                    val r = rows.getJSONArray(i)
                    if (r.getLong(6) >= now) continue
                    val c = JSONObject().put("time", r.getLong(0) / 1000L)
                        .put("open", r.getString(1).toDouble()).put("high", r.getString(2).toDouble())
                        .put("low", r.getString(3).toDouble()).put("close", r.getString(4).toDouble())
                        .put("volume", r.getString(5).toDouble())
                    validateCandle(c, seconds)
                    closed.add(c)
                }
                closed.takeLast(500).forEach { candles.put(it) }
                if (candles.length() < 220) throw IllegalStateException("کمتر از ۲۲۰ کندل بسته‌شده از Binance دریافت شد")
                return JSONObject().put("asset", asset.uppercase()).put("timeframe", tf)
                    .put("provider", "Binance").put("fallback_used", false)
                    .put("fetched_at", System.currentTimeMillis()).put("closed_candles_only", true)
                    .put("candles", candles)
            } catch (e: Exception) { primaryError = e.message ?: primaryError }
        }

        // Nobitex quotes in IRR; convert all OHLC prices into USDT before analysis.
        val pair = mapOf("BTC" to "BTCIRT", "DOGE" to "DOGEIRT", "ZEC" to "ZECIRT", "PEPE" to "PEPEIRT")[asset.uppercase()]!!
        val resolution = mapOf("5m" to "5", "15m" to "15", "1h" to "60", "4h" to "240", "1d" to "D", "1w" to "W")[tf]!!
        val book = JSONObject(get("https://apiv2.nobitex.ir/v3/orderbook/USDTIRT", 5000, 8000))
        val bids = book.getJSONArray("bids"); val asks = book.getJSONArray("asks")
        require(bids.length() > 0 && asks.length() > 0) { "Nobitex USDT/IRT order book is empty" }
        val bid = bids.getJSONArray(0).getString(0).toDouble()
        val ask = asks.getJSONArray(0).getString(0).toDouble()
        require(bid.isFinite() && ask.isFinite() && bid > 0 && ask >= bid) { "Invalid USDT/IRT quote" }
        val fx = (bid + ask) / 2.0
        val nowSec = now / 1000L
        val from = nowSec - seconds * 520L
        val raw = JSONObject(get("https://apiv2.nobitex.ir/market/udf/history?symbol=$pair&resolution=$resolution&from=$from&to=$nowSec", 6000, 10000))
        require(raw.optString("s") == "ok") { "Nobitex history unavailable (Binance: $primaryError)" }
        val ts = raw.getJSONArray("t"); val oo = raw.getJSONArray("o"); val hh = raw.getJSONArray("h")
        val ll = raw.getJSONArray("l"); val cc = raw.getJSONArray("c"); val vv = raw.getJSONArray("v")
        require(listOf(ts.length(), oo.length(), hh.length(), ll.length(), cc.length(), vv.length()).distinct().size == 1) {
            "Nobitex OHLCV arrays have inconsistent lengths"
        }
        val closed = mutableListOf<JSONObject>()
        for (i in 0 until ts.length()) {
            val t = ts.getLong(i)
            if (t + seconds > nowSec) continue
            val c = JSONObject().put("time", t).put("open", oo.getDouble(i) / fx)
                .put("high", hh.getDouble(i) / fx).put("low", ll.getDouble(i) / fx)
                .put("close", cc.getDouble(i) / fx).put("volume", vv.getDouble(i))
            validateCandle(c, seconds)
            closed.add(c)
        }
        closed.takeLast(500).forEach { candles.put(it) }
        require(candles.length() >= 220) { "کمتر از ۲۲۰ کندل بسته‌شده از Nobitex دریافت شد" }
        return JSONObject().put("asset", asset.uppercase()).put("timeframe", tf)
            .put("provider", "Nobitex").put("fallback_used", true)
            .put("primary_error", primaryError).put("quote_currency", "USDT")
            .put("usdt_irt_midpoint", fx).put("fetched_at", System.currentTimeMillis())
            .put("closed_candles_only", true).put("candles", candles)
    }

    private fun validateCandle(c: JSONObject, interval: Long) {
        val t = c.getLong("time")
        val o = c.getDouble("open"); val h = c.getDouble("high")
        val l = c.getDouble("low"); val close = c.getDouble("close"); val v = c.getDouble("volume")
        require(listOf(o, h, l, close, v).all { it.isFinite() } && t > 0 &&
            minOf(o, h, l, close) > 0 && v >= 0 && l <= minOf(o, close) &&
            h >= maxOf(o, close) && l <= h) { "Invalid OHLCV candle" }
    }

    private fun loadValidatedOnlineAI(asset: String, tf: String): JSONObject {
        require(asset.uppercase() in setOf("BTC", "DOGE", "ZEC", "PEPE"))
        intervalSeconds(tf)
        val payload = JSONObject(get("$aiBase/v1/analysis/${asset.uppercase()}?timeframe=$tf", 4500, 7000))
        val ml = payload.optJSONObject("ml_analysis") ?: throw IllegalStateException("Railway ML result missing")
        require(ml.optString("status") == "trained") { "Railway model is not trained" }
        val vote = ml.optDouble("model_agreement", Double.NaN)
        require(vote.isFinite() && vote in 0.67..1.0) { "AI agreement below 67%" }
        val direction = ml.optString("signal").uppercase()
        require(direction in setOf("LONG", "SHORT", "WAIT", "BUY", "SELL")) { "Invalid AI direction" }
        ml.put("signal", when (direction) { "BUY" -> "LONG"; "SELL" -> "SHORT"; else -> direction })
        val backtest = ml.optJSONObject("validation")?.optJSONObject("backtest")
            ?: throw IllegalStateException("Net out-of-sample backtest report missing")
        val trades = backtest.optInt("non_overlapping_trades", 0)
        val win = backtest.optDouble("net_win_rate", Double.NaN)
        val net = backtest.optDouble("net_return_pct", Double.NaN)
        val fee = backtest.optDouble("fee_per_side_pct", Double.NaN)
        val slip = backtest.optDouble("slippage_round_trip_pct", Double.NaN)
        require(backtest.optString("status") == "passed" && trades >= 30 &&
            win.isFinite() && win >= 0.51 && net.isFinite() && net > 0 &&
            fee.isFinite() && kotlin.math.abs(fee - 0.05) < 0.000001 &&
            slip.isFinite() && slip >= 0) { "AI model failed net out-of-sample validation" }
        return payload.put("_online_source", aiBase)
    }

    private fun get(address: String, connectMs: Int = 5000, readMs: Int = 8000): String {
        val c = URL(address).openConnection() as HttpURLConnection
        c.connectTimeout = connectMs; c.readTimeout = readMs
        c.requestMethod = "GET"; c.useCaches = false
        c.setRequestProperty("Accept", "application/json")
        c.setRequestProperty("User-Agent", "ARSLAN-PLUS-3/3.0 Android")
        return try {
            val code = c.responseCode
            val stream = if (code in 200..299) c.inputStream else c.errorStream
            val body = stream?.bufferedReader()?.use { it.readText() } ?: ""
            if (code !in 200..299) throw IllegalStateException("HTTP $code")
            body
        } finally { c.disconnect() }
    }

    override fun onBackPressed() {
        if (::web.isInitialized && web.canGoBack()) web.goBack() else super.onBackPressed()
    }
    override fun onDestroy() { if (::web.isInitialized) web.destroy(); io.shutdownNow(); super.onDestroy() }
}
