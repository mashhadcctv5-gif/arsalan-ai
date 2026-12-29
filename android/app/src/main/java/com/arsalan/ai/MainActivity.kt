package com.arsalan.ai

import android.app.Activity
import android.graphics.Color
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.View
import android.widget.*
import java.util.concurrent.Executors
import kotlin.math.max

class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    @Volatile private var isLoading = false
    private val autoRefresh = object : Runnable { override fun run() { if (!isLoading && !isFinishing) loadMarket(); mainHandler.postDelayed(this, 5000) } }
    private val bg = Color.rgb(9, 18, 33)
    private val panel = Color.rgb(16, 29, 48)
    private val muted = Color.rgb(151, 169, 191)
    private val mint = Color.rgb(47, 218, 174)
    private lateinit var status: TextView
    private lateinit var price: TextView
    private lateinit var chartTitle: TextView
    private lateinit var chart: CandleChartView
    private lateinit var signal: TextView
    private lateinit var confidence: TextView
    private lateinit var levels: TextView
    private lateinit var targets: TextView
    private lateinit var indicators: TextView
    private lateinit var details: TextView
    private lateinit var refresh: Button
    private val assetButtons = mutableMapOf<String, Button>()
    private val assetStates = mutableMapOf<String, TextView>()
    private lateinit var symbol: String
    private lateinit var interval: String
    private var candles: List<Candle> = emptyList()
    private var selectedSource = "Binance"

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = Color.rgb(40, 40, 48)
        window.navigationBarColor = Color.rgb(40, 40, 48)
        buildDashboard()
        loadMarket()
    }

    private fun buildDashboard() {
        val scroll = ScrollView(this).apply { setBackgroundColor(bg); isFillViewport = true }
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(16), dp(18), dp(16), dp(28)); layoutDirection = View.LAYOUT_DIRECTION_RTL }
        scroll.addView(root)
        root.addView(label("ارسلان پلاس ۲", 25f, Color.WHITE, true))
        root.addView(label("موتور تحلیل محلی • داده بازار زنده", 13f, muted))
        root.addView(space(14))
        val row1 = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        val row2 = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        listOf("BTC", "DOGE", "PEPE", "ZEC").forEachIndexed { i, a ->
            val box = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; gravity = Gravity.CENTER; setPadding(dp(7),dp(6),dp(7),dp(6)); background = android.graphics.drawable.GradientDrawable().apply { cornerRadius=dp(14).toFloat(); setColor(panel); setStroke(dp(1),Color.rgb(43,60,82)) } }
            val b = Button(this).apply { text=a; textSize=16f; isAllCaps=false; setTextColor(Color.WHITE); setBackgroundTintList(android.content.res.ColorStateList.valueOf(Color.rgb(38,61,86))); setOnClickListener { symbol=a+"USDT"; loadMarket() } }
            val st = label("بدون سیگنال",12f,muted)
            assetButtons[a]=b; assetStates[a]=st
            box.addView(b,LinearLayout.LayoutParams(-1,dp(54))); box.addView(st)
            (if(i<2) row1 else row2).addView(box,LinearLayout.LayoutParams(0,dp(92),1f).apply { setMargins(dp(3),dp(3),dp(3),dp(3)) })
        }
        root.addView(row1); root.addView(row2)
        val selectors = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
        val timeframes = listOf("5m","15m","1h","4h","1d","1w")
        val tf = Spinner(this).apply {
            background = android.graphics.drawable.GradientDrawable().apply {
                cornerRadius=dp(12).toFloat(); setColor(Color.rgb(38,75,116)); setStroke(dp(1),Color.rgb(92,157,225))
            }
            setPadding(dp(12),0,dp(12),0)
            val adapter = object : ArrayAdapter<String>(this@MainActivity, android.R.layout.simple_spinner_item, timeframes) {
                override fun getView(position:Int, convertView:View?, parent:android.view.ViewGroup):View {
                    return (super.getView(position,convertView,parent) as TextView).apply {
                        setTextColor(Color.WHITE); textSize=16f; gravity=Gravity.CENTER; setPadding(dp(6),dp(8),dp(6),dp(8))
                    }
                }
                override fun getDropDownView(position:Int, convertView:View?, parent:android.view.ViewGroup?):View {
                    return (super.getDropDownView(position,convertView,parent) as TextView).apply {
                        setTextColor(Color.WHITE); textSize=16f; setBackgroundColor(Color.rgb(24,43,67)); gravity=Gravity.CENTER; setPadding(dp(18),dp(12),dp(18),dp(12))
                    }
                }
            }
            adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
            this.adapter=adapter
            setSelection(1)
            onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
                override fun onNothingSelected(parent: android.widget.AdapterView<*>?) {}
                override fun onItemSelected(parent: android.widget.AdapterView<*>?, view: View?, position: Int, id: Long) { interval=timeframes[position]; if (::refresh.isInitialized) loadMarket() }
            }
        }
        selectors.addView(label("تایم‌فریم", 14f, muted), LinearLayout.LayoutParams(0, dp(48), 1f))
        selectors.addView(tf, LinearLayout.LayoutParams(0, dp(48), 1f))
        root.addView(selectors)
        val sourceRow=LinearLayout(this).apply { orientation=LinearLayout.HORIZONTAL; gravity=Gravity.CENTER_VERTICAL }
        sourceRow.addView(label("منبع داده",14f,muted),LinearLayout.LayoutParams(0,dp(48),1f))
        val sourceSpinner=Spinner(this).apply {
            background=android.graphics.drawable.GradientDrawable().apply { cornerRadius=dp(12).toFloat(); setColor(Color.rgb(38,75,116)); setStroke(dp(1),Color.rgb(92,157,225)) }
            val sources=listOf("Binance","Nobitex")
            adapter=ArrayAdapter(this@MainActivity,android.R.layout.simple_spinner_dropdown_item,sources).also { it.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }
            setSelection(0)
            onItemSelectedListener=object:android.widget.AdapterView.OnItemSelectedListener {
                override fun onNothingSelected(parent:android.widget.AdapterView<*>?) {}
                override fun onItemSelected(parent:android.widget.AdapterView<*>?,view:View?,position:Int,id:Long) {
                    val chosen=sources[position]
                    if(chosen!=selectedSource) { selectedSource=chosen; if(::refresh.isInitialized) loadMarket() }
                }
            }
        }
        sourceRow.addView(sourceSpinner,LinearLayout.LayoutParams(0,dp(48),1f))
        root.addView(sourceRow)
        refresh = Button(this).apply { text = "به‌روزرسانی داده و تحلیل"; isAllCaps = false; setOnClickListener { loadMarket() } }
        root.addView(refresh)
        status = label("در انتظار دریافت داده…", 12f, muted)
        root.addView(status)
        root.addView(space(8))
        val chartCard = card()
        chartTitle = label("نمودار بیت‌کوین • 15m", 19f, Color.WHITE, true)
        chartCard.addView(chartTitle)
        price = label("-- USDT", 25f, Color.WHITE, true)
        chartCard.addView(price)
        chartCard.addView(label("منبع داده و تعداد کندل‌های معتبر", 12f, muted))
        val chartActions=LinearLayout(this).apply { orientation=LinearLayout.HORIZONTAL; gravity=Gravity.CENTER_VERTICAL }
        val full=Button(this).apply {
            text="⛶  تمام‌صفحه"; isAllCaps=false; textSize=13f; setTextColor(Color.WHITE)
            backgroundTintList=android.content.res.ColorStateList.valueOf(Color.rgb(38,75,116))
            setOnClickListener { showFullscreenChart() }
        }
        chartActions.addView(full)
        chartCard.addView(chartActions)
        chart = CandleChartView(this).apply { setBackgroundColor(panel) }
        chartCard.addView(chart, LinearLayout.LayoutParams(-1, dp(420)).apply { topMargin = dp(12) })
        root.addView(chartCard)
        root.addView(space(12))
        val decision = card().apply { setBackgroundColor(Color.rgb(9, 55, 53)); setBackgroundResource(android.R.drawable.dialog_holo_light_frame) }
        decision.addView(label("تصمیم موتور", 17f, muted, true))
        signal = label("در انتظار تحلیل", 27f, Color.WHITE, true)
        decision.addView(signal)
        confidence = label("وضعیت اعتبارسنجی: در انتظار", 14f, mint)
        decision.addView(confidence)
        decision.addView(label("سطح سناریوی فنی با احتمال برد کالیبره‌شده یکسان نیست.", 12f, muted))
        val grid = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        levels = label("ورود مرجع: —\nحد ضرر: —", 15f, Color.WHITE)
        grid.addView(levels, LinearLayout.LayoutParams(0, dp(100), 1f))
        targets = label("تارگت محلی ۱: —\nتارگت محلی ۲: —", 15f, mint)
        grid.addView(targets, LinearLayout.LayoutParams(0, dp(100), 1f))
        decision.addView(grid)
        decision.addView(label("تارگت‌ها بر اساس ATR محاسبه می‌شوند؛ تضمین سود نیستند.", 12f, muted))
        root.addView(decision)
        root.addView(space(12))
        val ai = card()
        ai.addView(label("وضعیت هوش مصنوعی", 20f, Color.WHITE, true))
        ai.addView(label("مدل معتبر برای BTCUSDT هنوز تأیید نشده است. وضعیت: training_or_validation_pending. فقط مدل‌هایی که از آزمون walk-forward و دروازه کیفیت عبور کنند مجاز به تصمیم سیگنال هستند.", 14f, muted))
        ai.addView(label("موتور محلی اندیکاتورها را محاسبه می‌کند؛ تا زمان تأیید مستقل مدل، خروجی صرفاً سناریوی فنی است و سیگنال معاملاتی تأییدشده صادر نمی‌شود.", 13f, muted))
        root.addView(ai)
        root.addView(space(12))
        val ind = card()
        ind.addView(label("اندیکاتورهای مورد استفاده موتور محلی", 18f, Color.WHITE, true))
        indicators = label("EMA 20/50 • MACD • RSI 14 • ADX 14 • DI+/DI- • Donchian 20 • ATR 14", 14f, muted)
        ind.addView(indicators)
        root.addView(ind)
        root.addView(space(12))
        val detail = card()
        detail.addView(label("جزئیات تحلیل", 19f, Color.WHITE, true))
        details = label("پس از دریافت کندل‌ها، جزئیات تحلیل نمایش داده می‌شود.", 14f, muted)
        detail.addView(details)
        detail.addView(label("کارمزد محاسباتی: ۰٫۰۵٪ برای هر سمت معامله (۰٫۱۰٪ رفت‌وبرگشت)، پیش از لغزش. معاملات واقعی غیرفعال‌اند.", 13f, muted))
        root.addView(detail)
        setContentView(scroll)
    }

    private fun loadMarket() {
        if (!::refresh.isInitialized || isLoading) return
        isLoading = true
        refresh.isEnabled = false
        status.text = "در حال دریافت داده…"
        val s = if (::symbol.isInitialized) symbol else "BTCUSDT"
        val t = if (::interval.isInitialized) interval else "15m"
        symbol = s; interval = t
        worker.execute {
            val result = MarketEngine.load(this, s, t, selectedSource)
            val reference = if(s=="BTCUSDT") result else MarketEngine.load(this,"BTCUSDT",t,selectedSource)
            val a = if (result.candles.isNotEmpty()) LocalModel.analyze(result.candles) else null
            val assetAnalyses = listOf("BTC","DOGE","PEPE","ZEC").associateWith { asset ->
                val r = when(asset) { "BTC" -> reference; else -> if(asset+"USDT"==s) result else MarketEngine.load(this,asset+"USDT",t,selectedSource) }
                if(r.candles.isNotEmpty()) LocalModel.analyze(r.candles) else null
            }
            runOnUiThread {
                refresh.isEnabled = true
                isLoading = false
                candles = result.candles
                if (a == null || candles.isEmpty()) { status.text = "داده ناموجود: ${result.source}"; return@runOnUiThread }
                val last = candles.last()
                status.text = "● ${result.source}  |  منبع انتخابی: ${selectedSource}  |  ${candles.size} کندل • ${s} / ${t}"
                price.text = "${"%,.2f".format(last.close)} USDT"
                chartTitle.text = "نمودار ${s.removeSuffix("USDT")} • ${t}"
                chart.setCandles(candles)
                chart.setReferenceCandles(if(s=="BTCUSDT") emptyList() else reference.candles)
                val bullish = (if (a.ema20 > a.ema50) 1 else 0) + (if (a.plusDi > a.minusDi) 1 else 0) + (if (a.rsi >= 50.0) 1 else 0) + (if (last.close > (a.donchianHigh + a.donchianLow) / 2.0) 1 else 0)
                val bearish = 4 - bullish
                val direction = when { bullish >= 3 -> "خرید"; bearish >= 3 -> "فروش"; else -> "بدون سیگنال" }
val strength = (50 + kotlin.math.abs(bullish - bearish) * 8 + a.adx.coerceAtMost(40.0) / 10.0).toInt().coerceIn(50, 83)
signal.text = when(direction) { "خرید" -> "▲  خرید"; "فروش" -> "▼  فروش"; else -> "—  بدون سیگنال" }
signal.setTextColor(when(direction) { "خرید" -> mint; "فروش" -> Color.rgb(255,91,125); else -> muted })
listOf("BTC","DOGE","PEPE","ZEC").forEach { asset ->
                    val b=assetButtons[asset]; val st=assetStates[asset]; val aa=assetAnalyses[asset]
                    val vote=if(aa==null) "بدون سیگنال" else {
                        val bull=(if(aa.ema20>aa.ema50)1 else 0)+(if(aa.plusDi>aa.minusDi)1 else 0)+(if(aa.rsi>=50.0)1 else 0)
                        when { bull>=3 -> "خرید"; bull==0 -> "فروش"; else -> "بدون سیگنال" }
                    }
                    val col=when(vote) { "خرید" -> Color.rgb(16,105,82); "فروش" -> Color.rgb(112,43,62); else -> Color.rgb(38,61,86) }
                    b?.backgroundTintList=android.content.res.ColorStateList.valueOf(col)
                    st?.text=when(vote) { "خرید" -> "لانگ"; "فروش" -> "شورت"; else -> "بدون سیگنال" }
                    st?.setTextColor(when(vote) { "خرید" -> mint; "فروش" -> Color.rgb(255,111,139); else -> muted })
                }
                confidence.text = "قدرت سناریوی فنی: ${strength}% • احتمال برد کالیبره‌شده نیست • مدل AI تأییدنشده"
                val entry = last.close
                val isShort = direction == "فروش"
                val stop = if (isShort) entry + 1.5 * a.atr else entry - 1.5 * a.atr
                val tp1 = if (isShort) entry - 1.0 * a.atr else entry + a.atr
                val tp2 = if (isShort) entry - 2.0 * a.atr else entry + 2.0 * a.atr
                levels.text = "ورود مرجع\n${"%,.2f".format(entry)}\nحد ضرر\n${"%,.2f".format(stop)}"
                targets.text = "تارگت محلی ۱\n${"%,.2f".format(tp1)}\nتارگت محلی ۲\n${"%,.2f".format(tp2)}"
                chart.setLevels(entry, stop, tp1, tp2)
                indicators.text = "EMA20/50 • MACD • RSI14 • ADX14: ${"%.1f".format(a.adx)} • DI+: ${"%.1f".format(a.plusDi)} • DI-: ${"%.1f".format(a.minusDi)} • Donchian20: ${"%,.2f".format(a.donchianLow)} – ${"%,.2f".format(a.donchianHigh)} • ATR14"
                details.text = "EMA20: ${"%.4f".format(a.ema20)} • EMA50: ${"%.4f".format(a.ema50)}\nRSI14: ${"%.1f".format(a.rsi)} • MACD: ${"%.5f".format(a.macd)} • ATR14: ${"%.4f".format(a.atr)}\nADX14: ${"%.1f".format(a.adx)} • DI+: ${"%.1f".format(a.plusDi)} • DI-: ${"%.1f".format(a.minusDi)}\nDonchian20: ${"%,.2f".format(a.donchianLow)} – ${"%,.2f".format(a.donchianHigh)}\nنمونه‌های آموزشی محلی: ${a.samples} • مدل نیازمند آزمون walk-forward است."
            }
        }
    }

    private fun showFullscreenChart() {
        val dialog=android.app.Dialog(this, android.R.style.Theme_Black_NoTitleBar_Fullscreen)
        val frame=LinearLayout(this).apply { orientation=LinearLayout.VERTICAL; setBackgroundColor(bg); setPadding(dp(10),dp(12),dp(10),dp(10)) }
        val bar=LinearLayout(this).apply { orientation=LinearLayout.HORIZONTAL; gravity=Gravity.CENTER_VERTICAL }
        val title=label("نمودار ${if(::symbol.isInitialized) symbol else "BTCUSDT"} • ${if(::interval.isInitialized) interval else "15m"}",18f,Color.WHITE,true)
        bar.addView(title,LinearLayout.LayoutParams(0,dp(48),1f))
        val close=Button(this).apply { text="بستن"; isAllCaps=false; setOnClickListener { dialog.dismiss() } }
        bar.addView(close)
        frame.addView(bar)
        val big=CandleChartView(this).apply { setBackgroundColor(panel) }
        chart.copyStateTo(big)
        frame.addView(big,LinearLayout.LayoutParams(-1,0,1f))
        dialog.setContentView(frame)
        dialog.window?.setBackgroundDrawableResource(android.R.color.transparent)
        dialog.show()
        dialog.window?.setLayout(-1,-1)
    }

    private fun card() = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL; setPadding(dp(16), dp(16), dp(16), dp(16))
        setBackgroundColor(panel); background = android.graphics.drawable.GradientDrawable().apply { cornerRadius = dp(18).toFloat(); setColor(panel); setStroke(dp(1), Color.rgb(43, 60, 82)) }
    }
    private fun label(s: String, size: Float, color: Int, bold: Boolean = false) = TextView(this).apply {
        text = s; textSize = size; setTextColor(color); gravity = Gravity.RIGHT
        setPadding(dp(2), dp(7), dp(2), dp(7))
        if (bold) typeface = android.graphics.Typeface.DEFAULT_BOLD
    }
    private fun space(n: Int) = View(this).apply { layoutParams = LinearLayout.LayoutParams(1, dp(n)) }
    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()
    override fun onResume() { super.onResume(); mainHandler.removeCallbacks(autoRefresh); mainHandler.postDelayed(autoRefresh, 5000) }
    override fun onPause() { mainHandler.removeCallbacks(autoRefresh); super.onPause() }
    override fun onDestroy() { mainHandler.removeCallbacks(autoRefresh); worker.shutdownNow(); super.onDestroy() }
}
