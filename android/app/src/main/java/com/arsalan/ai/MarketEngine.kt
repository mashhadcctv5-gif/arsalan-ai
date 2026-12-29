package com.arsalan.ai

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import kotlin.math.*

data class Candle(val time: Long, val open: Double, val high: Double, val low: Double, val close: Double, val volume: Double)
data class MarketResult(val candles: List<Candle>, val source: String)
data class Analysis(val signal: String, val probability: Double, val rsi: Double, val ema20: Double, val ema50: Double, val macd: Double, val atr: Double, val adx: Double, val plusDi: Double, val minusDi: Double, val donchianHigh: Double, val donchianLow: Double, val samples: Int)

object MarketEngine {
    fun load(context: Context, symbol: String, interval: String): MarketResult {
        val prefs = context.getSharedPreferences("arsalan_market_cache", Context.MODE_PRIVATE)
        val key = "${symbol}_${interval}"
        try {
            val url = URL("https://api.binance.com/api/v3/klines?symbol=$symbol&interval=$interval&limit=500")
            val conn = (url.openConnection() as HttpURLConnection).apply { connectTimeout = 9000; readTimeout = 12000; requestMethod = "GET" }
            val arr = JSONArray(conn.inputStream.bufferedReader().use { it.readText() })
            val candles = (0 until arr.length()).map { i ->
                val row = arr.getJSONArray(i)
                Candle(row.getLong(0), row.getString(1).toDouble(), row.getString(2).toDouble(), row.getString(3).toDouble(), row.getString(4).toDouble(), row.getString(5).toDouble())
            }
            conn.disconnect()
            if (candles.size > 30) {
                save(prefs, key, candles)
                return MarketResult(candles, "Binance")
            }
        } catch (_: Exception) { }
        try {
            val pair = when (symbol) { "BTCUSDT" -> "BTCIRT"; "DOGEUSDT" -> "DOGEIRT"; "PEPEUSDT" -> "PEPEIRT"; "ZECUSDT" -> "ZECIRT"; else -> throw IllegalArgumentException("Nobitex pair unavailable for $symbol") }
            val resolution = when (interval) { "5m" -> "5"; "15m" -> "15"; "1h" -> "60"; "4h" -> "240"; else -> "D" }
            val now = System.currentTimeMillis() / 1000
            val url = URL("https://api.nobitex.ir/market/udf/history?symbol=$pair&resolution=$resolution&from=${now - 60L * 60L * 24L * 120L}&to=$now")
            val conn = (url.openConnection() as HttpURLConnection).apply { connectTimeout = 9000; readTimeout = 12000; setRequestProperty("User-Agent", "ArsalanPlus2/1.0") }
            val obj = JSONObject(conn.inputStream.bufferedReader().use { it.readText() })
            conn.disconnect()
            if (obj.optString("s") == "ok") {
                val t = obj.getJSONArray("t"); val o = obj.getJSONArray("o"); val h = obj.getJSONArray("h")
                val l = obj.getJSONArray("l"); val c = obj.getJSONArray("c"); val v = obj.getJSONArray("v")
                val candles = (0 until t.length()).map { i -> Candle(t.getLong(i) * 1000, o.getDouble(i), h.getDouble(i), l.getDouble(i), c.getDouble(i), v.optDouble(i, 0.0)) }
                if (candles.size > 30) { save(prefs, key, candles); return MarketResult(candles, "Nobitex") }
            }
        } catch (_: Exception) { }
        val cached = read(prefs, key)
        return MarketResult(cached, if (cached.isNotEmpty()) "حافظه محلی (آفلاین)" else "Binance و Nobitex ناموفق")
    }

    private fun save(prefs: android.content.SharedPreferences, key: String, data: List<Candle>) {
        val arr = JSONArray()
        data.forEach { c -> arr.put(JSONObject().put("t", c.time).put("o", c.open).put("h", c.high).put("l", c.low).put("c", c.close).put("v", c.volume)) }
        prefs.edit().putString(key, arr.toString()).apply()
    }
    private fun read(prefs: android.content.SharedPreferences, key: String): List<Candle> = try {
        val a = JSONArray(prefs.getString(key, "[]"))
        (0 until a.length()).map { i -> val o = a.getJSONObject(i); Candle(o.getLong("t"), o.getDouble("o"), o.getDouble("h"), o.getDouble("l"), o.getDouble("c"), o.optDouble("v")) }
    } catch (_: Exception) { emptyList() }
}

object LocalModel {
    fun analyze(c: List<Candle>): Analysis {
        val closes = c.map { it.close }
        val e20 = ema(closes, 20); val e50 = ema(closes, 50)
        val rsi = rsi(closes, 14); val macd = ema(closes, 12).last() - ema(closes, 26).last()
        val atr = atr(c, 14)\n        val dmi = dmi(c, 14)\n        val donchian = c.takeLast(20)\n        val donchianHigh = donchian.maxOfOrNull { it.high } ?: 0.0\n        val donchianLow = donchian.minOfOrNull { it.low } ?: 0.0
        val rows = ArrayList<Pair<DoubleArray, Double>>()
        for (i in 60 until c.size - 3) {
            val f = features(c, i)
            val y = if (c[i + 3].close > c[i].close * 1.001) 1.0 else 0.0
            rows.add(f to y)
        }
        val weights = DoubleArray(5)
        repeat(220) {
            val grad = DoubleArray(5)
            rows.forEach { (x, y) ->
                val p = sigmoid(dot(weights, x))
                for (j in weights.indices) grad[j] += (p - y) * x[j]
            }
            val rate = 0.08 / max(1, rows.size)
            for (j in weights.indices) weights[j] -= rate * (grad[j] + if (j == 0) 0.0 else 0.015 * weights[j])
        }
        val p = if (rows.size >= 30) sigmoid(dot(weights, features(c, c.size - 1))) else 0.5
        val signal = when { rows.size < 30 -> "WAIT"; p >= 0.58 -> "LONG"; p <= 0.42 -> "SHORT"; else -> "WAIT" }
        return Analysis(signal, p, rsi, e20.last(), e50.last(), macd, atr, dmi[0], dmi[1], dmi[2], donchianHigh, donchianLow, rows.size)
    }

    private fun features(c: List<Candle>, i: Int): DoubleArray {
        val cl = c.take(i + 1).map { it.close }
        val e8 = ema(cl, 8).last(); val e21 = ema(cl, 21).last(); val e50 = ema(cl, 50).last()
        val r = rsi(cl, 14) / 100.0
        val momentum = cl.last() / cl[max(0, cl.size - 4)] - 1.0
        val volatility = c.subList(max(1, i - 13), i + 1).map { (it.high - it.low) / max(it.close, 1e-12) }.average()
        return doubleArrayOf(1.0, ((e8 / e21) - 1.0) * 100.0, ((e21 / e50) - 1.0) * 100.0, (r - 0.5) * 2.0, momentum * 100.0 / max(0.001, volatility * 100.0))
    }
    private fun dot(a: DoubleArray, b: DoubleArray) = a.indices.sumOf { a[it] * b[it] }
    private fun sigmoid(x: Double) = 1.0 / (1.0 + exp(-x.coerceIn(-30.0, 30.0)))
    private fun ema(v: List<Double>, period: Int): List<Double> {
        if (v.isEmpty()) return emptyList()
        val k = 2.0 / (period + 1.0); val out = ArrayList<Double>(v.size); var prev = v.first()
        v.forEachIndexed { i, x -> prev = if (i == 0) x else x * k + prev * (1 - k); out.add(prev) }
        return out
    }
    private fun rsi(v: List<Double>, n: Int): Double {
        if (v.size < n + 1) return 50.0
        var gain = 0.0; var loss = 0.0
        for (i in v.size - n until v.size) { val d = v[i] - v[i - 1]; if (d > 0) gain += d else loss -= d }
        if (loss == 0.0) return 100.0
        return 100.0 - 100.0 / (1.0 + gain / loss)
    }

    private fun dmi(c: List<Candle>, n: Int): DoubleArray {
        if (c.size < n + 2) return doubleArrayOf(0.0, 0.0, 0.0)
        val tr = ArrayList<Double>(); val plus = ArrayList<Double>(); val minus = ArrayList<Double>()
        for (i in 1 until c.size) {
            val cur = c[i]; val prev = c[i - 1]
            val up = cur.high - prev.high
            val down = prev.low - cur.low
            plus.add(if (up > down && up > 0) up else 0.0)
            minus.add(if (down > up && down > 0) down else 0.0)
            tr.add(max(cur.high - cur.low, max(abs(cur.high - prev.close), abs(cur.low - prev.close))))
        }
        val start = max(0, tr.size - n)
        val atrSum = tr.drop(start).sum().coerceAtLeast(1e-12)
        val pdi = 100.0 * plus.drop(start).sum() / atrSum
        val mdi = 100.0 * minus.drop(start).sum() / atrSum
        val dx = 100.0 * abs(pdi - mdi) / max(1e-12, pdi + mdi)
        return doubleArrayOf(dx, pdi, mdi)
    }
\n    private fun atr(c: List<Candle>, n: Int): Double {
        if (c.size < 2) return 0.0
        return c.takeLast(n).mapIndexed { i, x ->
            val prev = c[(c.size - n + i - 1).coerceAtLeast(0)].close
            max(x.high - x.low, max(abs(x.high - prev), abs(x.low - prev)))
        }.average()
    }
}
