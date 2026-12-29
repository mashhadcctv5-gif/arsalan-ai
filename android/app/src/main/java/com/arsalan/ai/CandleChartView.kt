package com.arsalan.ai

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Color
import android.graphics.DashPathEffect
import android.view.View
import kotlin.math.max
import kotlin.math.min

class CandleChartView(context: Context) : View(context) {
    private var data: List<Candle> = emptyList()
    private var referenceData: List<Candle> = emptyList()
    private var entry: Double? = null
    private var stop: Double? = null
    private var target1: Double? = null
    private var target2: Double? = null
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)

    fun setCandles(candles: List<Candle>) { data = candles.takeLast(90); invalidate() }
    fun setReferenceCandles(candles: List<Candle>) { referenceData = candles.takeLast(90); invalidate() }
    fun setLevels(entryPrice: Double, stopPrice: Double, firstTarget: Double, secondTarget: Double) {
        entry = entryPrice; stop = stopPrice; target1 = firstTarget; target2 = secondTarget; invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val left = 16f; val right = width - 104f; val top = 18f; val bottom = height - 28f
        paint.color = Color.rgb(38, 53, 73); paint.strokeWidth = 1f; paint.pathEffect = null
        for (i in 0..5) { val y = top + (bottom - top) * i / 5f; canvas.drawLine(left, y, right, y, paint); paint.color=Color.rgb(151,169,191); paint.textSize=11f; canvas.drawText("--",right+8f,y+4f,paint); paint.color=Color.rgb(38,53,73) }
        if (data.size < 2) return
        val levelValues = listOfNotNull(entry, stop, target1, target2)
        val refValues = referenceData.map { it.close }
        val minP = min(data.minOf { it.low }, min(levelValues.minOrNull() ?: data.minOf { it.low }, refValues.minOrNull() ?: data.minOf { it.low }))
        val maxP = max(data.maxOf { it.high }, max(levelValues.maxOrNull() ?: data.maxOf { it.high }, refValues.maxOrNull() ?: data.maxOf { it.high }))
        val range = max(1e-12, maxP - minP)
        fun mapY(p: Double) = bottom - ((p - minP) / range).toFloat() * (bottom - top)
        for(i in 0..5) { val v=maxP-(maxP-minP)*i/5.0; paint.color=Color.rgb(151,169,191); paint.textSize=11f; paint.pathEffect=null; canvas.drawText("%,.2f".format(v),right+7f,top+(bottom-top)*i/5f+4f,paint) }
        val slot = (right - left) / data.size
        data.forEachIndexed { i, c ->
            val x = left + slot * (i + 0.5f)
            val up = c.close >= c.open
            paint.color = if (up) Color.rgb(38, 205, 157) else Color.rgb(245, 91, 123)
            paint.strokeWidth = 1.5f; paint.pathEffect = null
            canvas.drawLine(x, mapY(c.high), x, mapY(c.low), paint)
            val bodyTop = min(mapY(c.open), mapY(c.close)); val bodyBottom = max(mapY(c.open), mapY(c.close))
            canvas.drawRect(x - max(1.3f, slot * .29f), bodyTop, x + max(1.3f, slot * .29f), max(bodyTop + 1.5f, bodyBottom), paint)
        }
        if (referenceData.size > 1) {
            val path = android.graphics.Path()
            referenceData.forEachIndexed { i, candle ->
                val x = left + (right-left) * i / (referenceData.size-1).toFloat()
                val y = mapY(candle.close)
                if (i == 0) path.moveTo(x,y) else path.lineTo(x,y)
            }
            paint.color = Color.argb(150, 244, 205, 92); paint.strokeWidth = 2f; paint.style = Paint.Style.STROKE; paint.pathEffect = null
            canvas.drawPath(path, paint); paint.style = Paint.Style.FILL
        }
        drawLevel(canvas, left, right, ::mapY, entry, Color.rgb(100, 177, 255), "ورود")
        drawLevel(canvas, left, right, ::mapY, stop, Color.rgb(245, 91, 123), "حد ضرر")
        drawLevel(canvas, left, right, ::mapY, target1, Color.rgb(47, 218, 174), "هدف ۱")
        drawLevel(canvas, left, right, ::mapY, target2, Color.rgb(47, 218, 174), "هدف ۲")
    }

    private fun drawLevel(canvas: Canvas, left: Float, right: Float, yFn: (Double) -> Float, value: Double?, color: Int, title: String) {
        if (value == null || !value.isFinite()) return
        val yy = yFn(value)
        paint.color = color; paint.strokeWidth = 1.8f; paint.pathEffect = DashPathEffect(floatArrayOf(3f, 6f), 0f)
        canvas.drawLine(left, yy, right, yy, paint)
        paint.pathEffect = null; paint.textSize = 10f; paint.typeface = android.graphics.Typeface.DEFAULT_BOLD
        canvas.drawText("$title  ${"%.2f".format(value)}", right + 4f, (yy - 5f).coerceAtLeast(12f), paint)
    }
}
