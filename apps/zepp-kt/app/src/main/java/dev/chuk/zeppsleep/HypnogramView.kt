package dev.chuk.zeppsleep

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.view.View

/** Two stacked per-minute stage bars: the Zepp result on top, ground truth below. */
class HypnogramView(ctx: Context) : View(ctx) {

    var zepp: String = ""
    var window: String = ""
    var gt: String = ""

    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val label = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#9aa0a6"); textSize = 22f
    }

    private fun colorOf(c: Char): Int = when (c) {
        'D' -> Color.parseColor("#3b4ea0")   // deep
        'L' -> Color.parseColor("#5a9bd8")   // light
        'R' -> Color.parseColor("#7dc5a0")   // rem
        'W' -> Color.parseColor("#e0a458")   // awake
        else -> Color.parseColor("#2a2d33")  // no data
    }

    override fun onMeasure(w: Int, h: Int) {
        setMeasuredDimension(MeasureSpec.getSize(w), (150 * resources.displayMetrics.density).toInt())
    }

    override fun onDraw(canvas: Canvas) {
        val n = maxOf(zepp.length, window.length, gt.length, 1)
        val w = width.toFloat()
        val barH = height / 4f
        val step = w / n
        fun row(s: String, top: Float) {
            for (i in 0 until n) {
                paint.color = colorOf(s.getOrElse(i) { '-' })
                canvas.drawRect(i * step, top, (i + 1) * step + 1f, top + barH * 0.8f, paint)
            }
        }
        row(zepp, 0f)
        canvas.drawText("Zepp full", 0f, barH * 0.95f + 14f, label)
        row(window, barH * 1.3f)
        canvas.drawText("Zepp window-locked", 0f, barH * 2.25f + 14f, label)
        row(gt, barH * 2.6f)
        canvas.drawText("Whoop", 0f, barH * 3.55f + 14f, label)
    }
}
