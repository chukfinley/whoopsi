package dev.chuk.zeppsleep

import org.json.JSONArray
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

/**
 * Runs the vendor pipeline on a [Night] and turns the raw minute indices into real
 * clock times, a hypnogram, a Zepp sleep score and (when ground truth is supplied)
 * per-stage accuracy.
 */
object SleepRunner {

    private val STAGES = listOf("awake", "light", "deep", "rem")

    data class NightResult(
        val date: String,
        val minuteBase: Int,
        val count: Int,
        val today: Int,
        val rawModes: IntArray,
        val onsetMin: Int,
        val offsetMin: Int,
        val onsetClock: String,
        val offsetClock: String,
        val totalSleepMin: Int,
        val deepMin: Int,
        val lightMin: Int,
        val remMin: Int,
        val awakeMin: Int,
        val wasoMin: Int,
        val wasoCount: Int,
        val scoreSleepMin: Int,
        val score: Int,
        val scoreParts: ZeppNative.ScoreParts?,
        val accuracy: Double,
        val kappa: Double,
        val scoredMinutes: Int,
        val hypnoZepp: String,
        val hypnoHrStage: String,
        val accuracyHrStage: Double,
        val kappaHrStage: Double,
        val scoredHrStage: Int,
        val winOnsetClock: String,
        val winOffsetClock: String,
        val hypnoGt: String,
        val gtOnsetClock: String,
        val gtOffsetClock: String,
        val onsetErrMin: Int,
        val offsetErrMin: Int,
        /** stage per minute offset from local midnight (for the chart) */
        val stages: Map<Int, String>,
    )

    private fun clock(midnightTs: Long, tzOffsetMin: Int, minute: Int): String {
        if (midnightTs == 0L) return "--:--"
        val fmt = SimpleDateFormat("HH:mm", Locale.US)
        fmt.timeZone = TimeZone.getTimeZone("UTC")
        return fmt.format(Date((midnightTs + minute * 60L + tzOffsetMin * 60L) * 1000L))
    }

    fun run(n: Night): NightResult? {
        val r = ZeppNative.sleepFull(
            n.person, n.remFlag, n.algoPrev, n.algoTarget, n.algoNext, n.hrPrev, n.hrTarget,
        ) ?: return null

        // The buffer starts at prev-day midnight when a previous day was supplied, so
        // minute i of the buffer is (i + base) minutes after the TARGET day's midnight.
        val base = if (r.count >= 1440) -(r.count - 1440) else 0

        val stages = HashMap<Int, String>()
        for (i in 0 until r.count) {
            val name = ZeppNative.stageName(r.modes[i])
            if (name in STAGES) stages[i + base] = name
        }

        // startSleep/stopSleep are already TARGET-midnight relative (negative = the
        // evening before), while the dataItem buffer starts at the previous midnight.
        // Adding `base` to them was the day-long "time jump" seen in earlier runs.
        val onset = r.startSleep
        val offset = r.stopSleep
        val deep = stages.count { it.value == "deep" }
        val light = stages.count { it.value == "light" }
        val rem = stages.count { it.value == "rem" }
        val awake = stages.count { it.value == "awake" }

        // WASO = awake minutes strictly inside the sleep window, and how many bouts.
        var waso = 0
        var bouts = 0
        var prevAwake = false
        for (m in onset..offset) {
            val isAwake = stages[m] == "awake"
            if (isAwake) {
                waso++
                if (!prevAwake) bouts++
            }
            prevAwake = isAwake
        }

        val totalSleep = if (r.totalSleepMin > 0) r.totalSleepMin else deep + light + rem

        // --- ground-truth comparison ------------------------------------------
        val conf = Array(4) { IntArray(4) }
        n.gt.forEach { (minute, gtStage) ->
            val zs = stages[minute]
            val gi = STAGES.indexOf(gtStage)
            val zi = STAGES.indexOf(zs)
            if (gi >= 0 && zi >= 0) conf[gi][zi]++
        }
        var total = 0
        var hit = 0
        for (i in 0..3) for (j in 0..3) {
            total += conf[i][j]; if (i == j) hit += conf[i][j]
        }
        val acc = if (total > 0) hit * 100.0 / total else 0.0
        val kappa = kappa(conf, total)

        // --- second path: HeartRateClass::sleep_stage locked to a known window ---
        // Same recipe as the host harness: build the minute array over the union of
        // the sleep window and the ground-truth range, not the whole two days.
        var hrStages: Map<Int, String> = emptyMap()
        if (n.winStart != null && n.winStop != null && n.hrPrev != null) {
            val gtKeys = n.gt.keys
            var lo = minOf(n.winStart, gtKeys.minOrNull() ?: n.winStart)
            var hi = maxOf(n.winStop, gtKeys.maxOrNull() ?: n.winStop)
            lo = maxOf(lo, -1440); hi = minOf(hi, 1439)
            val len = hi - lo + 1
            if (len >= 30) {
                fun hrAt(m: Int): Double {
                    val b = when {
                        m in 0..1439 -> n.hrTarget[m]
                        m in -1440..-1 -> n.hrPrev[1440 + m]
                        else -> 254.toByte()
                    }
                    return (b.toInt() and 0xFF).toDouble()
                }
                fun actAt(m: Int): Byte = when {
                    m in 0..1439 -> n.actTarget?.get(m) ?: n.algoTarget[m * 7 + 1]
                    m in -1440..-1 -> n.actPrev?.get(1440 + m) ?: n.algoPrev?.get((1440 + m) * 7 + 1) ?: 35
                    else -> 35
                }
                val hr = DoubleArray(len) { hrAt(lo + it) }
                val act = ByteArray(len) { actAt(lo + it) }
                val start = (n.winStart - lo).coerceIn(0, len - 1)
                val stop = (n.winStop - lo).coerceIn(0, len - 1)
                val codes = ZeppNative.hrStage(hr, act, start, stop, n.remFlag)
                if (codes != null) {
                    val m = HashMap<Int, String>()
                    for (i in codes.indices) {
                        val name = ZeppNative.stageName(codes[i])
                        if (name in STAGES) m[i + lo] = name
                    }
                    hrStages = m
                }
            }
        }
        // The score is computed on the window-locked staging whenever a real sleep
        // window is known (the band gives us one). The library's own window detection
        // is unusable on Whoop data — it lands hours off — so scoring on it would only
        // measure that failure.
        val useWindow = hrStages.isNotEmpty() && n.winStart != null && n.winStop != null
        val scoreOnset = if (useWindow) n.winStart!! else onset
        val scoreStop = if (useWindow) n.winStop!! else offset
        val scoreStages = if (useWindow) hrStages else stages
        var sWaso = 0
        var sBouts = 0
        var sPrevAwake = false
        var sSleep = 0
        for (m in scoreOnset..scoreStop) {
            when (scoreStages[m]) {
                "awake" -> { sWaso++; if (!sPrevAwake) sBouts++; sPrevAwake = true }
                "deep", "light", "rem" -> { sSleep++; sPrevAwake = false }
                else -> sPrevAwake = false
            }
        }
        if (sSleep == 0) sSleep = totalSleep
        val startHour = ((scoreOnset % 1440) + 1440) % 1440 / 60f
        val parts = ZeppNative.sleepScore(sSleep, n.person[3], sWaso, sBouts, startHour)

        val confHr = Array(4) { IntArray(4) }
        n.gt.forEach { (minute, gtStage) ->
            val gi = STAGES.indexOf(gtStage)
            val zi = STAGES.indexOf(hrStages[minute])
            if (gi >= 0 && zi >= 0) confHr[gi][zi]++
        }
        var totalHr = 0
        var hitHr = 0
        for (i in 0..3) for (j in 0..3) { totalHr += confHr[i][j]; if (i == j) hitHr += confHr[i][j] }

        val gtMin = n.gt.keys.minOrNull() ?: 0
        val gtMax = n.gt.keys.maxOrNull() ?: 0
        val lo = minOf(gtMin, onset)
        val hi = maxOf(gtMax, offset)

        return NightResult(
            date = n.date, minuteBase = base, count = r.count, today = r.today,
            rawModes = r.modes,
            onsetMin = onset, offsetMin = offset,
            onsetClock = clock(n.midnightTs, n.tzOffsetMin, onset),
            offsetClock = clock(n.midnightTs, n.tzOffsetMin, offset),
            totalSleepMin = totalSleep,
            deepMin = deep, lightMin = light, remMin = rem, awakeMin = awake,
            wasoMin = if (useWindow) sWaso else waso,
            wasoCount = if (useWindow) sBouts else bouts,
            scoreSleepMin = sSleep,
            score = parts?.score ?: 0, scoreParts = parts,
            accuracy = acc, kappa = kappa, scoredMinutes = total,
            hypnoZepp = hypno(stages, lo, hi),
            hypnoHrStage = hypno(hrStages, lo, hi),
            accuracyHrStage = if (totalHr > 0) hitHr * 100.0 / totalHr else 0.0,
            kappaHrStage = kappa(confHr, totalHr),
            scoredHrStage = totalHr,
            winOnsetClock = n.winStart?.let { clock(n.midnightTs, n.tzOffsetMin, it) } ?: "--:--",
            winOffsetClock = n.winStop?.let { clock(n.midnightTs, n.tzOffsetMin, it) } ?: "--:--",
            hypnoGt = hypno(n.gt, lo, hi),
            gtOnsetClock = clock(n.midnightTs, n.tzOffsetMin, gtMin),
            gtOffsetClock = clock(n.midnightTs, n.tzOffsetMin, gtMax),
            onsetErrMin = onset - gtMin,
            offsetErrMin = offset - gtMax,
            stages = stages,
        )
    }

    private fun kappa(conf: Array<IntArray>, n: Int): Double {
        if (n == 0) return 0.0
        var po = 0.0
        var pe = 0.0
        for (i in 0..3) {
            po += conf[i][i].toDouble() / n
            val row = conf[i].sum().toDouble()
            val col = (0..3).sumOf { conf[it][i] }.toDouble()
            pe += (row / n) * (col / n)
        }
        return if (pe < 1.0) (po - pe) / (1 - pe) else 0.0
    }

    private fun hypno(stages: Map<Int, String>, lo: Int, hi: Int): String =
        (lo..hi).map {
            when (stages[it]) {
                "deep" -> 'D'; "light" -> 'L'; "rem" -> 'R'; "awake" -> 'W'; else -> '-'
            }
        }.joinToString("")

    fun toJson(results: List<NightResult>): String {
        val arr = JSONArray()
        results.forEach { r ->
            arr.put(JSONObject().apply {
                put("date", r.date)
                put("minute_base", r.minuteBase)
                put("count", r.count)
                put("today", r.today)
                put("modes_b64", android.util.Base64.encodeToString(
                    ByteArray(r.rawModes.size) { r.rawModes[it].toByte() },
                    android.util.Base64.NO_WRAP))
                put("onset_min", r.onsetMin)
                put("offset_min", r.offsetMin)
                put("onset_clock", r.onsetClock)
                put("offset_clock", r.offsetClock)
                put("gt_onset_clock", r.gtOnsetClock)
                put("gt_offset_clock", r.gtOffsetClock)
                put("onset_err_min", r.onsetErrMin)
                put("offset_err_min", r.offsetErrMin)
                put("total_sleep_min", r.totalSleepMin)
                put("deep_min", r.deepMin)
                put("light_min", r.lightMin)
                put("rem_min", r.remMin)
                put("awake_min", r.awakeMin)
                put("waso_min", r.wasoMin)
                put("waso_count", r.wasoCount)
                put("score_sleep_min", r.scoreSleepMin)
                put("score", r.score)
                put("score_duration", r.scoreParts?.duration ?: 0f)
                put("score_start", r.scoreParts?.start ?: 0f)
                put("score_waso", r.scoreParts?.waso ?: 0f)
                put("accuracy", r.accuracy)
                put("kappa", r.kappa)
                put("scored_minutes", r.scoredMinutes)
                put("hypno_zepp", r.hypnoZepp)
                put("hypno_hr_stage", r.hypnoHrStage)
                put("accuracy_hr_stage", r.accuracyHrStage)
                put("scored_minutes_hr_stage", r.scoredHrStage)
                put("win_onset_clock", r.winOnsetClock)
                put("win_offset_clock", r.winOffsetClock)
                put("kappa_hr_stage", r.kappaHrStage)
                put("hypno_gt", r.hypnoGt)
            })
        }
        return JSONObject().put("nights", arr).toString()
    }
}
