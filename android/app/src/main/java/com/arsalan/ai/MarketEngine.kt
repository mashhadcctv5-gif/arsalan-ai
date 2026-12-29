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
    fun load(context: Context, symbol: String, interval: String, preferredSource: String = "AUTO"): MarketResult {
        val prefs = context.getSharedPreferences("arsalan_market_cache", Context.MODE_PRIVATE)
        val key = "${symbol}_${interval}"
        if (preferredSource != "Nobitex") try {
            val url = URL("https://api.binance.com/api/v3/klines?symbol=$symbol&interval=$interval&limit=500")
            val conn = (url.openConnection() as HttpURLConnection).apply { connectTimeout = 12000; readTimeout = 15000; requestMethod = "GET"; setRequestProperty("Accept","application/json"); setRequestProperty("User-Agent","ArsalanPlus2/2.0 Android") }
            val arr = JSONArray(conn.inputStream.bufferedReader().use { it.readText() }); conn.disconnect()
            val rows = (0 until arr.length()).map { i ->
                val r = arr.getJSONArray(i)
                Candle(r.getLong(0), r.getString(1).toDouble(), r.getString(2).toDouble(), r.getString(3).toDouble(), r.getString(4).toDouble(), r.getString(5).toDouble())
            }
            if (rows.size > 30) { save(prefs, key, rows); return MarketResult(rows, "Binance") }
        } catch (_: Exception) { }
        if (preferredSource != "Binance") try {
            // Nobitex USDT-quoted markets return prices directly in Tether; never use IRT pairs here.
            val pair = symbol
            if (pair.isNotEmpty()) {
                val res = when (interval) { "5m" -> "5"; "15m" -> "15"; "1h" -> "60"; "4h" -> "240"; else -> "D" }
                val now = System.currentTimeMillis() / 1000
                val url = URL("https://apiv2.nobitex.ir/market/udf/history?symbol=$pair&resolution=$res&countback=500&to=$now")
                val conn = (url.openConnection() as HttpURLConnection).apply { connectTimeout = 9000; readTimeout = 12000; requestMethod = "GET"; setRequestProperty("Accept","application/json"); setRequestProperty("User-Agent","ArsalanPlus2/2.0 Android") }
                val code=conn.responseCode
                val stream=if(code in 200..299) conn.inputStream else conn.errorStream
                val body=stream?.bufferedReader()?.use { it.readText() } ?: ""
                conn.disconnect()
                val obj=JSONObject(body)
                if (obj.optString("s") == "ok" && obj.has("t") && obj.getJSONArray("t").length()>0) {
                    val t=obj.getJSONArray("t"); val o=obj.getJSONArray("o"); val h=obj.getJSONArray("h")
                    val l=obj.getJSONArray("l"); val c=obj.getJSONArray("c"); val v=obj.getJSONArray("v")
                    val rows=(0 until t.length()).map { i -> Candle(t.getLong(i)*1000,o.getDouble(i),h.getDouble(i),l.getDouble(i),c.getDouble(i),v.optDouble(i)) }
                    if (rows.size > 10) {
                        val normalized = if(interval=="1w") rows.groupBy { it.time / 604800L }.values.map { week ->
                            val sorted=week.sortedBy { it.time }; Candle(sorted.first().time*1000,sorted.first().open,sorted.maxOf { it.high },sorted.minOf { it.low },sorted.last().close,sorted.sumOf { it.volume })
                        } else rows
                        save(prefs,key,normalized); return MarketResult(normalized,"Nobitex")
                    }
                }
            }
        } catch (_: Exception) { }
        val cached = read(prefs,key)
        return MarketResult(cached, if (cached.isEmpty()) "Nobitex: جفت‌ارز USDT در دسترس نیست یا داده دریافت نشد" else "حافظه محلی (آفلاین؛ منبع انتخابی: $preferredSource)")
    }
    private fun save(p: android.content.SharedPreferences,k:String,rows:List<Candle>) {
        val a=JSONArray()
        rows.forEach { a.put(JSONObject().put("t",it.time).put("o",it.open).put("h",it.high).put("l",it.low).put("c",it.close).put("v",it.volume)) }
        p.edit().putString(k,a.toString()).apply()
    }
    private fun read(p:android.content.SharedPreferences,k:String):List<Candle> = try {
        val a=JSONArray(p.getString(k,"[]"))
        (0 until a.length()).map { i -> val o=a.getJSONObject(i); Candle(o.getLong("t"),o.getDouble("o"),o.getDouble("h"),o.getDouble("l"),o.getDouble("c"),o.optDouble("v")) }
    } catch (_:Exception) { emptyList() }
}

object LocalModel {
    fun analyze(c:List<Candle>):Analysis {
        val close=c.map { it.close }
        val e20=ema(close,20); val e50=ema(close,50)
        val r=rsi(close,14); val m=ema(close,12).last()-ema(close,26).last()
        val a=atr(c,14); val d=dmi(c,14); val dc=c.takeLast(20)
        val donchianHigh=dc.maxOf { it.high }; val donchianLow=dc.minOf { it.low }
        val rows=ArrayList<Pair<DoubleArray,Double>>()
        for(i in 60 until c.size-3) rows.add(features(c,i) to if(c[i+3].close>c[i].close*1.001) 1.0 else 0.0)
        val w=DoubleArray(5)
        repeat(220) {
            val g=DoubleArray(5)
            rows.forEach { (x,y) -> val p=sigmoid(dot(w,x)); for(j in w.indices) g[j]+=(p-y)*x[j] }
            val rate=0.08/max(1,rows.size)
            for(j in w.indices) w[j]-=rate*(g[j]+if(j==0) 0.0 else 0.015*w[j])
        }
        val prob=if(rows.size>=30) sigmoid(dot(w,features(c,c.size-1))) else 0.5
        val sig=when { rows.size<30 -> "WAIT"; prob>=0.58 -> "LONG"; prob<=0.42 -> "SHORT"; else -> "WAIT" }
        return Analysis(sig,prob,r,e20.last(),e50.last(),m,a,d[0],d[1],d[2],donchianHigh,donchianLow,rows.size)
    }
    private fun features(c:List<Candle>,i:Int):DoubleArray {
        val cl=c.take(i+1).map { it.close }; val e8=ema(cl,8).last(); val e21=ema(cl,21).last(); val e50=ema(cl,50).last()
        val rr=rsi(cl,14)/100.0; val mom=cl.last()/cl[max(0,cl.size-4)]-1.0
        val vol=c.subList(max(1,i-13),i+1).map { (it.high-it.low)/max(it.close,1e-12) }.average()
        return doubleArrayOf(1.0,(e8/e21-1)*100,(e21/e50-1)*100,(rr-0.5)*2,mom*100/max(0.001,vol*100))
    }
    private fun dot(a:DoubleArray,b:DoubleArray)=a.indices.sumOf { a[it]*b[it] }
    private fun sigmoid(x:Double)=1.0/(1.0+exp(-x.coerceIn(-30.0,30.0)))
    private fun ema(v:List<Double>,n:Int):List<Double> {
        if(v.isEmpty()) return emptyList()
        val k=2.0/(n+1); var prev=v.first(); val out=ArrayList<Double>()
        v.forEachIndexed { i,x -> prev=if(i==0)x else x*k+prev*(1-k); out.add(prev) }
        return out
    }
    private fun rsi(v:List<Double>,n:Int):Double {
        if(v.size<n+1) return 50.0
        var gain=0.0; var loss=0.0
        for(i in v.size-n until v.size) { val z=v[i]-v[i-1]; if(z>0)gain+=z else loss-=z }
        if(loss==0.0) return 100.0
        return 100-100/(1+gain/loss)
    }
    private fun atr(c:List<Candle>,n:Int):Double {
        val start=max(1,c.size-n)
        return (start until c.size).map { i -> max(c[i].high-c[i].low,max(abs(c[i].high-c[i-1].close),abs(c[i].low-c[i-1].close))) }.average()
    }
    private fun dmi(c:List<Candle>,n:Int):DoubleArray {
        val start=max(1,c.size-n); var tr=0.0; var plus=0.0; var minus=0.0
        for(i in start until c.size) {
            val up=c[i].high-c[i-1].high; val down=c[i-1].low-c[i].low
            plus+=if(up>down && up>0)up else 0.0; minus+=if(down>up && down>0)down else 0.0
            tr+=max(c[i].high-c[i].low,max(abs(c[i].high-c[i-1].close),abs(c[i].low-c[i-1].close)))
        }
        val p=100*plus/max(tr,1e-12); val m=100*minus/max(tr,1e-12)
        return doubleArrayOf(100*abs(p-m)/max(p+m,1e-12),p,m)
    }
}
