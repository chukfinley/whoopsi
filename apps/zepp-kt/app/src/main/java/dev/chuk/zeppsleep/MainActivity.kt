package dev.chuk.zeppsleep

import android.graphics.Color
import android.graphics.Typeface
import android.os.Bundle
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Dev harness UI: load the nights JSON, run the ORIGINAL Zepp staging on it, show
 * the resulting sleep times / stages / score next to the Whoop ground truth.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var status: TextView
    private lateinit var list: LinearLayout
    private val api by lazy { ApiServer(this) }

    private val bg = Color.parseColor("#16181d")
    private val fg = Color.parseColor("#e8eaed")
    private val dim = Color.parseColor("#9aa0a6")

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(bg)
            setPadding(24, 36, 24, 24)
        }
        root.addView(TextView(this).apply {
            text = "Zepp sleep engine — Whoop data"
            setTextColor(fg); textSize = 20f; setTypeface(null, Typeface.BOLD)
        })
        status = TextView(this).apply {
            setTextColor(dim); textSize = 12f; setPadding(0, 8, 0, 8)
        }
        root.addView(status)

        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        row.addView(button("Fetch libs") { fetchLibs() })
        row.addView(button("Run nights") { runNights() })
        root.addView(row)

        list = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        root.addView(ScrollView(this).apply {
            addView(list)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
        })
        setContentView(root)

        api.start()
        refreshStatus()
    }

    private fun button(text: String, onClick: () -> Unit) = Button(this).apply {
        this.text = text
        setOnClickListener { onClick() }
    }

    private fun refreshStatus() {
        val libs = ZeppLibs.present(this)
        val syms = if (ZeppLibs.ready(this)) ZeppNative.open(ZeppLibs.dir(this).absolutePath) else emptyMap()
        val ok = syms.values.count { it }
        status.text = "libs: ${if (libs.isEmpty()) "none" else libs.joinToString()}\n" +
                "symbols resolved: $ok/${syms.size}   api: http://127.0.0.1:8787\n" +
                "input: ${File(getExternalFilesDir(null), "zepp_in.json").absolutePath}"
    }

    private fun fetchLibs() = CoroutineScope(Dispatchers.Main).launch {
        status.text = "downloading vendor libs…"
        val msg = withContext(Dispatchers.IO) {
            runCatching { ZeppLibs.fetch(this@MainActivity, ZeppLibs.urlFromConfig(this@MainActivity)) }
                .getOrElse { "download failed: $it" }
        }
        status.text = msg
        refreshStatus()
    }

    private fun runNights() = CoroutineScope(Dispatchers.Main).launch {
        val inFile = File(getExternalFilesDir(null), "zepp_in.json")
        if (!inFile.exists()) { status.text = "no ${inFile.name} — push one first"; return@launch }
        if (!ZeppLibs.ready(this@MainActivity)) { status.text = "vendor libs missing"; return@launch }
        status.text = "running…"
        list.removeAllViews()

        val results = withContext(Dispatchers.Default) {
            ZeppNative.open(ZeppLibs.dir(this@MainActivity).absolutePath)
            Night.parseList(inFile.readText()).mapNotNull { SleepRunner.run(it) }
        }
        withContext(Dispatchers.IO) {
            File(getExternalFilesDir(null), "zepp_out.json").writeText(SleepRunner.toJson(results))
        }

        fun wavg(sel: (SleepRunner.NightResult) -> Pair<Double, Int>): Double {
            val w = results.sumOf { sel(it).second }
            return if (w == 0) 0.0 else results.sumOf { sel(it).first * sel(it).second } / w
        }
        val accFull = wavg { it.accuracy to it.scoredMinutes }
        val accWin = wavg { it.accuracyHrStage to it.scoredHrStage }
        status.text = ("%d nights · Zepp full pipeline %.1f%% · window-locked stager %.1f%% " +
                "· algo12 reference 76.9%% · wrote zepp_out.json")
            .format(results.size, accFull, accWin)

        results.forEach { list.addView(card(it)) }
    }

    private fun card(r: SleepRunner.NightResult): LinearLayout {
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(20, 20, 20, 20)
            setBackgroundColor(Color.parseColor("#1f2229"))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply { setMargins(0, 16, 0, 0) }
        }
        val head = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        head.addView(TextView(this).apply {
            text = r.date
            setTextColor(fg); textSize = 16f; setTypeface(null, Typeface.BOLD)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        head.addView(TextView(this).apply {
            text = "score ${r.score}"
            setTextColor(Color.parseColor("#7dc5a0")); textSize = 16f
            gravity = Gravity.END
        })
        box.addView(head)

        box.addView(TextView(this).apply {
            setTextColor(dim); textSize = 12f
            text = "Zepp window  ${r.onsetClock} → ${r.offsetClock}   " +
                    "sleep ${fmt(r.totalSleepMin)}  D${r.deepMin} L${r.lightMin} R${r.remMin} W${r.awakeMin}\n" +
                    "Whoop window ${r.gtOnsetClock} → ${r.gtOffsetClock}   " +
                    "onset %+d min  wake %+d min\n".format(r.onsetErrMin, r.offsetErrMin) +
                    "full pipeline %.1f%% (k %.2f, %d min) · window-locked %.1f%% (k %.2f, %d min)\n"
                        .format(r.accuracy, r.kappa, r.scoredMinutes,
                                r.accuracyHrStage, r.kappaHrStage, r.scoredHrStage) +
                    "score on ${fmt(r.scoreSleepMin)} sleep, WASO ${r.wasoMin} min / ${r.wasoCount}x  ·  parts " +
                    "dur %.2f start %.2f waso %.2f".format(
                        r.scoreParts?.duration ?: 0f, r.scoreParts?.start ?: 0f,
                        r.scoreParts?.waso ?: 0f)
        })
        box.addView(HypnogramView(this).apply {
            zepp = r.hypnoZepp; window = r.hypnoHrStage; gt = r.hypnoGt
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        })
        return box
    }

    private fun fmt(min: Int) = "%dh%02d".format(min / 60, min % 60)
}
