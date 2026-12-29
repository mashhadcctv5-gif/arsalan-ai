package com.arsalan.ai

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Color
import android.view.View
import kotlin.math.max
import kotlin.math.min

class CandleChartView(context: Context) : View(context) {
    private var data: List<Candle> = emptyList()
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    fun setCandles(candles: List<Candle>) { data = candles.takeLast(90); invalidate() }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val left = 18f; val right = width - 12f; val top = 18f; val bottom = height - 20f
        paint.color = Color.rgb(45, 58, 76); paint.strokeWidth = 1f
        for (i in 0..4) { val y = top + (bottom - top) * i / 4f; canvas.drawLine(left, y, right, y, paint) }
        if (data.size < 2) return
        val minP = data.minOf { it.low }; val maxP = data.maxOf { it.high }; val range = max(1e-12, maxP - minP)
        fun y(p: Double) = bottom - ((p - minP) / range).toFloat() * (bottom - top)
        val slot = (right - left) / data.size
        data.forEachIndexed { i, c ->
            val x = left + slot * (i + 0.5f)
            val up = c.close >= c.open
            paint.color = if (up) Color.rgb(38, 205, 137) else Color.rgb(245, 91, 103)
            paint.strokeWidth = 1.4f
            canvas.drawLine(x, y(c.high), x, y(c.low), paint)
            val bodyTop = min(y(c.open), y(c.close)); val bodyBottom = max(y(c.open), y(c.close))
            canvas.drawRect(x - max(1.2f, slot * .28f), bodyTop, x + max(1.2f, slot * .28f), max(bodyTop + 1.5f, bodyBottom), paint)
        }
    }
}
