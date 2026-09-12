package dev.chuk.zeppsleep

import android.util.Base64
import org.json.JSONArray
import org.json.JSONObject

/**
 * One night of Whoop-derived input, in the exact per-minute encoding the Zepp
 * library expects (see services/zepp-native/harness/STAGE_INPUT_SPEC.md).
 *
 *  - `algo*` = 1440 records of 7 bytes:
 *    [0] sportMode  [1] activity  [2] steps  [3] retain  [4] posture
 *    [5] deepProb   [6] remProb
 *  - `hr*` = 1440 bytes, one bpm per minute, 254 = missing. Full days are required:
 *    processData normalises HR against the whole day's baseline.
 *
 * Minute 0 of the target arrays is LOCAL midnight of `date`; `midnightTs` carries the
 * matching epoch so every minute index maps back to a real clock time.
 */
data class Night(
    val date: String,
    val midnightTs: Long,
    val tzOffsetMin: Int,
    val person: IntArray,
    val remFlag: Int,
    val algoPrev: ByteArray?,
    val algoTarget: ByteArray,
    val algoNext: ByteArray?,
    val hrPrev: ByteArray?,
    val hrTarget: ByteArray,
    /** unscaled per-minute activity byte (optional; falls back to the algo record) */
    val actPrev: ByteArray?,
    val actTarget: ByteArray?,
    /** ground truth: minute offset from local midnight -> stage name (optional) */
    val gt: Map<Int, String>,
    /** optional known sleep window (minutes from local midnight) for the window-locked stager */
    val winStart: Int? = null,
    val winStop: Int? = null,
) {
    companion object {
        private fun b64(o: JSONObject, key: String): ByteArray? =
            if (o.has(key) && !o.isNull(key)) Base64.decode(o.getString(key), Base64.DEFAULT) else null

        fun parseList(json: String): List<Night> {
            val root = JSONObject(json)
            val arr: JSONArray = root.optJSONArray("nights") ?: JSONArray()
            return (0 until arr.length()).map { i -> parse(arr.getJSONObject(i)) }
        }

        fun parse(o: JSONObject): Night {
            val p = o.optJSONArray("person")
            val person = IntArray(5) { idx -> p?.optInt(idx) ?: intArrayOf(1, 178, 75, 30, 8000)[idx] }
            val gt = HashMap<Int, String>()
            o.optJSONObject("gt")?.let { g ->
                g.keys().forEach { k -> gt[k.toInt()] = g.getString(k) }
            }
            return Night(
                date = o.getString("date"),
                midnightTs = o.optLong("midnight_ts"),
                tzOffsetMin = o.optInt("tz_offset_min"),
                person = person,
                remFlag = o.optInt("rem_flag", 1),
                algoPrev = b64(o, "algo_prev"),
                algoTarget = b64(o, "algo_target")!!,
                algoNext = b64(o, "algo_next"),
                hrPrev = b64(o, "hr_prev"),
                hrTarget = b64(o, "hr_target")!!,
                actPrev = b64(o, "act_prev"),
                actTarget = b64(o, "act_target"),
                gt = gt,
                winStart = if (o.has("win_start")) o.getInt("win_start") else null,
                winStop = if (o.has("win_stop")) o.getInt("win_stop") else null,
            )
        }
    }
}
