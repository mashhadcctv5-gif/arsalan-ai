package com.arsalan.ai

import android.app.Activity
import android.graphics.Color
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.widget.*
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    private lateinit var status: TextView
    private lateinit var price: TextView
    private lateinit var signal: TextView
    private lateinit var detail: TextView
    private lateinit var chart: CandleChartView
    private lateinit var assetSpinner: Spinner
    private lateinit var timeframeSpinner: Spinner
    private lateinit var refresh: Button
    private var currentCandles: List<Candle> = emptyList()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = Color.rgb(9, 15, 27)
        window.navigationBarColor = Color.rgb(9, 15, 27)
        window.decorView.systemUiVisibility = 0
        buildScreen()
        loadMarket()
    }

    private fun buildScreen() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(14), dp(16), dp(16))
            setBackgroundColor(Color.rgb(9, 15, 27))
        }
        val scroller = ScrollView(this)
        val content = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val heading = TextView(this).apply {
            text = "ARSALAN PLUS 2"
            textSize = 23f
            setTextColor(Color.WHITE)
            typeface = android.graphics.Typeface.create("sans-serif", android.graphics.Typeface.BOLD)
        }
        content.addView(heading)
        content.addView(TextView(this).apply {
            text = "تحلیل‌گر مستقل بازار | پردازش روی دستگاه"
            textSize = 13f; setTextColor(Color.LTGRAY)
            setPadding(0, dp(4), 0, dp(14))
        })
        val selectors = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
        assetSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, listOf("BTCUSDT", "DOGEUSDT", "ETHUSDT", "BNBUSDT"))
        }
        timeframeSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, listOf("5m", "15m", "1h", "4h", "1d"))
            setSelection(2)
        }
        selectors.addView(assetSpinner, LinearLayout.LayoutParams(0, dp(48), 1f))
        selectors.addView(timeframeSpinner, LinearLayout.LayoutParams(0, dp(48), 1f))
        content.addView(selectors)
        refresh = Button(this).apply { text = "دریافت داده و تحلیل محلی"; setOnClickListener { loadMarket() } }
        content.addView(refresh)
        status = label("آماده", 12f, Color.LTGRAY)
        content.addView(status)
        price = label("--", 25f, Color.WHITE)
        content.addView(price)
        chart = CandleChartView(this).apply { setBackgroundColor(Color.rgb(14, 23, 39)) }
        content.addView(chart, LinearLayout.LayoutParams(-1, dp(260)).apply { topMargin = dp(12); bottomMargin = dp(12) })
        signal = label("سیگنال: در انتظار داده", 21f, Color.YELLOW)
        content.addView(signal)
        detail = label("مدل محلی پس از دریافت کندل‌ها آموزش داده می‌شود.", 14f, Color.LTGRAY)
        content.addView(detail)
        content.addView(label("شاخص‌های محلی", 17f, Color.WHITE).apply { setPadding(0, dp(18), 0, dp(6)) })
        content.addView(label("EMA 20 / EMA 50  •  RSI 14  •  MACD  •  ATR 14", 13f, Color.LTGRAY))
        content.addView(label("داده‌ها ابتدا از Binance دریافت می‌شوند؛ در صورت خطا، دریافت از Nobitex امتحان می‌شود. آخرین داده ذخیره‌شده برای تحلیل آفلاین باقی می‌ماند.", 12f, Color.GRAY).apply { setPadding(0, dp(18), 0, dp(8)) })
        scroller.addView(content)
        root.addView(scroller)
        setContentView(root)
    }

    private fun label(value: String, size: Float, color: Int) = TextView(this).apply {
        text = value; textSize = size; setTextColor(color); setPadding(0, dp(5), 0, dp(5))
    }

    private fun loadMarket() {
        refresh.isEnabled = false
        status.text = "در حال دریافت داده و اجرای تحلیل روی گوشی…"
        val symbol = assetSpinner.selectedItem.toString()
        val interval = timeframeSpinner.selectedItem.toString()
        worker.execute {
            val result = MarketEngine.load(this, symbol, interval)
            runOnUiThread {
                refresh.isEnabled = true
                currentCandles = result.candles
                if (result.candles.isEmpty()) {
                    status.text = "داده‌ای در دسترس نیست: ${result.source}"
                    signal.text = "سیگنال: نامشخص"
                    return@runOnUiThread
                }
                val analysis = LocalModel.analyze(result.candles)
                val last = result.candles.last()
                status.text = "منبع: ${result.source}  |  تعداد کندل: ${result.candles.size}  |  مدل: آموزش محلی"
                price.text = "${symbol}: ${"%.6f".format(last.close)}"
                chart.setCandles(result.candles)
                val color = when (analysis.signal) { "LONG" -> Color.rgb(54, 220, 145); "SHORT" -> Color.rgb(255, 100, 100); else -> Color.YELLOW }
                signal.setTextColor(color)
                signal.text = "سیگنال: ${analysis.signal}  |  احتمال صعود: ${"%.1f".format(analysis.probability * 100)}٪"
                detail.text = "RSI: ${"%.1f".format(analysis.rsi)}   EMA20: ${"%.6f".format(analysis.ema20)}   EMA50: ${"%.6f".format(analysis.ema50)}\nMACD: ${"%.6f".format(analysis.macd)}   ATR14: ${"%.6f".format(analysis.atr)}\nنمونه‌های آموزش: ${analysis.samples}  |  افق پیش‌بینی: 3 کندل"
            }
        }
    }

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()
    override fun onDestroy() { worker.shutdownNow(); super.onDestroy() }
}
