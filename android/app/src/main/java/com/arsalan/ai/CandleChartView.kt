package com.arsalan.ai

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Path
import android.view.View
import android.view.MotionEvent
import android.view.ScaleGestureDetector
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
    private var visibleCount = 75f
    private var endIndex = 0f
    private var lastTouchX = 0f
    private val density get() = resources.displayMetrics.density
    private val scaledDensity get() = resources.displayMetrics.scaledDensity
    private fun dp(v: Float) = v * density
    private fun sp(v: Float) = v * scaledDensity
    private val scaleDetector = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        override fun onScale(detector: ScaleGestureDetector): Boolean {
            visibleCount = (visibleCount / detector.scaleFactor).coerceIn(12f, 450f)
            invalidate()
            return true
        }
    })

    fun setCandles(candles: List<Candle>) {
        data = candles.takeLast(500)
        endIndex = data.size.toFloat()
        invalidate()
    }
    fun setReferenceCandles(candles: List<Candle>) { referenceData = candles.takeLast(500); invalidate() }
    fun setLevels(entryPrice: Double, stopPrice: Double, firstTarget: Double, secondTarget: Double) {
        entry = entryPrice; stop = stopPrice; target1 = firstTarget; target2 = secondTarget; invalidate()
    }
    fun copyStateTo(other: CandleChartView) {
        other.data = data; other.referenceData = referenceData
        other.entry = entry; other.stop = stop; other.target1 = target1; other.target2 = target2
        other.visibleCount = visibleCount; other.endIndex = endIndex; other.invalidate()
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        scaleDetector.onTouchEvent(event)
        when(event.actionMasked) {
            MotionEvent.ACTION_DOWN -> { lastTouchX = event.x; parent?.requestDisallowInterceptTouchEvent(true); return true }
            MotionEvent.ACTION_MOVE -> if(!scaleDetector.isInProgress) {
                val dx = event.x-lastTouchX
                val slot = (width-112f)/visibleCount.coerceAtLeast(1f)
                endIndex = (endIndex - dx/slot).coerceIn(visibleCount.coerceAtMost(data.size.toFloat()), data.size.toFloat())
                lastTouchX = event.x
                invalidate()
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> parent?.requestDisallowInterceptTouchEvent(false)
        }
        return true
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val left=18f; val right=width-dp(96f); val top=24f; val bottom=height-34f
        if(data.size<2 || right<=left || bottom<=top) return
        val end=endIndex.coerceIn(2f,data.size.toFloat()).toInt()
        val count=visibleCount.toInt().coerceIn(2,data.size)
        val start=(end-count).coerceAtLeast(0)
        val shown=data.subList(start,end)
        val low=shown.minOf { it.low }; val high=shown.maxOf { it.high }
        val levels=listOfNotNull(entry,stop,target1,target2).filter { it.isFinite() }
        val minP=min(low,levels.minOrNull() ?: low)
        val maxP=max(high,levels.maxOrNull() ?: high)
        val pad=(maxP-minP)*0.07
        val floor=minP-pad; val ceiling=maxP+pad
        val range=max(1e-12,ceiling-floor)
        fun y(v:Double)=bottom-((v-floor)/range).toFloat()*(bottom-top)

        paint.pathEffect=null; paint.strokeWidth=1f; paint.color=Color.rgb(38,53,73)
        for(i in 0..6) {
            val yy=top+(bottom-top)*i/6f
            canvas.drawLine(left,yy,right,yy,paint)
            val value=ceiling-range*i/6.0
            paint.color=Color.rgb(210,222,238); paint.textSize=sp(13f)
            canvas.drawText("%,.2f".format(value),right+dp(7f),yy+sp(4f),paint)
            paint.color=Color.rgb(38,53,73)
        }
        val slot=(right-left)/shown.size
        shown.forEachIndexed { i,c ->
            val x=left+slot*(i+.5f)
            val up=c.close>=c.open
            paint.color=if(up) Color.rgb(38,205,157) else Color.rgb(245,91,123)
            paint.strokeWidth=max(dp(1.2f),slot*.12f); paint.pathEffect=null
            canvas.drawLine(x,y(c.high),x,y(c.low),paint)
            val bodyTop=min(y(c.open),y(c.close)); val bodyBottom=max(y(c.open),y(c.close))
            val bodyW=max(dp(2.4f),slot*.66f)
            canvas.drawRect(x-bodyW/2,bodyTop,x+bodyW/2,max(bodyTop+dp(2f),bodyBottom),paint)
        }
        // BTC benchmark is rebased to the selected asset's price range, so it never distorts candle scaling.
        if(referenceData.size>1) {
            val refs=referenceData.takeLast(shown.size)
            val base=refs.first().close
            val first=shown.first().close
            val last=shown.last().close
            val pctRange=max(1e-9,refs.maxOf { it.close }/base-refs.minOf { it.close }/base)
            val scale=(ceiling-floor)*.72/pctRange
            val path=Path()
            refs.forEachIndexed { i,c ->
                val pct=c.close/base-1.0
                val mapped=(first+last)/2.0 + pct*scale
                val xx=left+(right-left)*i/(refs.size-1).toFloat()
                val yy=(y(mapped.coerceIn(floor,ceiling))-dp(18f)).coerceIn(top+dp(5f),bottom-dp(5f))
                if(i==0) path.moveTo(xx,yy) else path.lineTo(xx,yy)
            }
            paint.color=Color.argb(115,244,205,92); paint.strokeWidth=dp(2f)
            paint.style=Paint.Style.STROKE; paint.pathEffect=null; canvas.drawPath(path,paint); paint.style=Paint.Style.FILL
        }
        drawLevel(canvas,left,right,::y,entry,Color.rgb(100,177,255),"ورود")
        drawLevel(canvas,left,right,::y,stop,Color.rgb(245,91,123),"حد ضرر")
        drawLevel(canvas,left,right,::y,target1,Color.rgb(47,218,174),"هدف ۱")
        drawLevel(canvas,left,right,::y,target2,Color.rgb(47,218,174),"هدف ۲")
        paint.color=Color.rgb(190,205,224); paint.textSize=sp(11f)
        canvas.drawText("برای زوم دو انگشت و برای جابه‌جایی یک انگشت را بکشید",left,bottom+dp(24f),paint)
    }

    private fun drawLevel(canvas:Canvas,left:Float,right:Float,yFn:(Double)->Float,value:Double?,color:Int,title:String) {
        if(value==null || !value.isFinite()) return
        val yy=yFn(value)
        paint.color=color; paint.strokeWidth=dp(1.8f); paint.pathEffect=DashPathEffect(floatArrayOf(dp(3f),dp(6f)),0f)
        canvas.drawLine(left,yy,right,yy,paint)
        paint.pathEffect=null; paint.textSize=sp(11f); paint.typeface=android.graphics.Typeface.DEFAULT_BOLD
        canvas.drawText("$title  ${"%.2f".format(value)}",right+4f,(yy-dp(5f)).coerceAtLeast(dp(14f)),paint)
    }
}
