package com.arsalan.ai

import android.annotation.SuppressLint
import android.app.Activity
import android.os.Bundle
import android.webkit.JavascriptInterface
import android.webkit.WebChromeClient
import android.webkit.WebView
import android.webkit.WebViewClient
import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private lateinit var web: WebView
    private val io = Executors.newSingleThreadExecutor()
    private val aiBase = "https://arslan-server-production.up.railway.app"

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = android.graphics.Color.rgb(10, 15, 25)
        window.navigationBarColor = android.graphics.Color.rgb(10, 15, 25)
        web = WebView(this).apply {
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.allowFileAccess = true
            settings.loadsImagesAutomatically = true
            settings.defaultTextEncodingName = "UTF-8"
            webViewClient = WebViewClient()
            webChromeClient = WebChromeClient()
            addJavascriptInterface(Bridge(), "Arsalan")
        }
        setContentView(web)
        web.loadUrl("file:///android_asset/index.html")
    }

    inner class Bridge {
        @JavascriptInterface fun loadMarket(asset: String, timeframe: String) {
            io.execute {
                val symbol = asset.uppercase() + "USDT"
                val interval = timeframe
                var payload: JSONObject? = null
                var provider = "Binance"
                try {
                    val raw = get("https://api.binance.com/api/v3/klines?symbol=$symbol&interval=$interval&limit=500")
                    val rows = JSONArray(raw)
                    val candles = JSONArray()
                    for (i in 0 until rows.length()) {
                        val r = rows.getJSONArray(i)
                        val c = JSONObject()
                        c.put("time", r.getLong(0) / 1000)
                        c.put("open", r.getString(1).toDouble())
                        c.put("high", r.getString(2).toDouble())
                        c.put("low", r.getString(3).toDouble())
                        c.put("close", r.getString(4).toDouble())
                        c.put("volume", r.getString(5).toDouble())
                        candles.put(c)
                    }
                    payload = JSONObject().put("asset", asset).put("timeframe", timeframe).put("provider", provider).put("candles", candles)
                } catch (_: Exception) {
                    provider = "Nobitex"
                    try {
                        val now = System.currentTimeMillis() / 1000
                        val seconds = when(timeframe) { "5m" -> 300; "15m" -> 900; "1h" -> 3600; "4h" -> 14400; "1d" -> 86400; "1w" -> 604800; else -> 3600 }
                        val from = now - seconds * 500
                        val raw = get("https://api.nobitex.ir/market/udf/history?symbol=${asset.uppercase()}USDT&resolution=${when(timeframe) { "5m"->"5"; "15m"->"15"; "1h"->"60"; "4h"->"240"; "1d"->"D"; else->"W" }}&from=$from&to=$now")
                        val j = JSONObject(raw)
                        if (j.optString("s") != "ok") throw Exception("Nobitex history unavailable")
                        val candles = JSONArray()
                        val ts=j.getJSONArray("t"); val o=j.getJSONArray("o"); val h=j.getJSONArray("h"); val l=j.getJSONArray("l"); val c=j.getJSONArray("c"); val v=j.getJSONArray("v")
                        for(i in 0 until ts.length()) candles.put(JSONObject().put("time",ts.getLong(i)).put("open",o.getDouble(i)).put("high",h.getDouble(i)).put("low",l.getDouble(i)).put("close",c.getDouble(i)).put("volume",v.getDouble(i)))
                        payload = JSONObject().put("asset",asset).put("timeframe",timeframe).put("provider",provider).put("candles",candles)
                    } catch (e: Exception) {
                        payload = JSONObject().put("error", e.message ?: "No market feed")
                    }
                }
                val result = payload ?: JSONObject().put("error","Market data unavailable")
                runOnUiThread { web.evaluateJavascript("window.onMarketData(${JSONObject.quote(result.toString())})", null) }
            }
        }

        @JavascriptInterface fun loadAI(asset: String, timeframe: String) {
            io.execute {
                val result = try {
                    JSONObject(get("$aiBase/v1/analysis/$asset?timeframe=$timeframe"))
                } catch (e: Exception) { JSONObject().put("error", e.message ?: "AI service unavailable") }
                runOnUiThread { web.evaluateJavascript("window.onAIData(${JSONObject.quote(result.toString())})", null) }
            }
        }
    }

    private fun get(address: String): String {
        val c = (URL(address).openConnection() as HttpURLConnection)
        c.connectTimeout = 7000
        c.readTimeout = 12000
        c.requestMethod = "GET"
        c.setRequestProperty("User-Agent", "ArsalanPlus3/3.0 Android")
        return try {
            val stream = if (c.responseCode in 200..299) c.inputStream else c.errorStream
            val body = stream.bufferedReader().use { it.readText() }
            if (c.responseCode !in 200..299) throw Exception("HTTP ${c.responseCode}")
            body
        } finally { c.disconnect() }
    }

    override fun onBackPressed() {
        if (::web.isInitialized && web.canGoBack()) web.goBack() else super.onBackPressed()
    }
    override fun onDestroy() { if (::web.isInitialized) web.destroy(); io.shutdownNow(); super.onDestroy() }
}