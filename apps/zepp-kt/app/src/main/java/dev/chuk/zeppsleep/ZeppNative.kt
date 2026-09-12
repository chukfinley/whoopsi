package dev.chuk.zeppsleep

/**
 * JNI bridge to the ORIGINAL Zepp/Huami arm64 algorithm libraries.
 *
 * The vendor `.so` files are never shipped in this repo or the APK — [ZeppLibs]
 * downloads them at runtime. [open] must succeed before any other call.
 */
object ZeppNative {

    init {
        System.loadLibrary("zeppjni")
    }

    /** Stage codes as emitted by SleepClass (ZEPP_INPUT_SPEC.md §mode codes). */
    const val DEEP = 5
    const val LIGHT = 4
    const val REM = 8
    const val AWAKE = 7
    const val AWAKE_EDIT = 9
    const val NONWEAR = 3

    fun stageName(mode: Int): String = when (mode) {
        DEEP -> "deep"
        LIGHT -> "light"
        REM -> "rem"
        AWAKE, AWAKE_EDIT -> "awake"
        NONWEAR -> "nonwear"
        else -> "none"
    }

    private external fun nativeOpen(dir: String): String

    private external fun nativeSleepFull(
        person: IntArray, remFlag: Int,
        algoPrev: ByteArray?, algoTarget: ByteArray, algoNext: ByteArray?,
        hrPrev: ByteArray?, hrTarget: ByteArray,
    ): IntArray?

    private external fun nativeHrStage(
        hr: DoubleArray, activity: ByteArray, start: Int, stop: Int, remFlag: Int,
    ): IntArray?

    private external fun nativeSleepScore(
        sleepMinutes: Int, age: Int, wasoMinutes: Int, wasoCount: Int, startHour: Float,
    ): FloatArray?

    /** dlopen the vendor libs in [dir]; returns which algorithm symbols resolved. */
    fun open(dir: String): Map<String, Boolean> =
        nativeOpen(dir).split(';').filter { it.contains('=') }.associate {
            val (k, v) = it.split('=')
            k to (v == "1")
        }

    data class Segment(val start: Int, val stop: Int, val mode: Int)

    /**
     * Result of the full vendor pipeline. Minute indices are relative to the START of
     * the buffer that was passed in (prev-day midnight when a prev day is supplied),
     * see [Night.minuteBase].
     */
    data class FullResult(
        val count: Int,
        val today: Int,
        val startSleep: Int,
        val stopSleep: Int,
        val totalSleepMin: Int,
        val remMin: Int,
        val nonRemMin: Int,
        val remCount: Int,
        val awakeCount: Int,
        val segments: List<Segment>,
        val modes: IntArray,
    )

    fun sleepFull(
        person: IntArray, remFlag: Int,
        algoPrev: ByteArray?, algoTarget: ByteArray, algoNext: ByteArray?,
        hrPrev: ByteArray?, hrTarget: ByteArray,
    ): FullResult? {
        val a = nativeSleepFull(person, remFlag, algoPrev, algoTarget, algoNext, hrPrev, hrTarget)
            ?: return null
        val count = a[0]
        val nseg = a[10]
        val segs = ArrayList<Segment>(nseg)
        var p = 11
        repeat(nseg) {
            segs.add(Segment(a[p], a[p + 1], a[p + 2])); p += 3
        }
        val modes = IntArray(count) { a[p + it] }
        return FullResult(
            count = count, today = a[1],
            startSleep = a[2], stopSleep = a[3], totalSleepMin = a[4],
            remMin = a[5], nonRemMin = a[6], remCount = a[7], awakeCount = a[8],
            segments = segs, modes = modes,
        )
    }

    fun hrStage(hr: DoubleArray, activity: ByteArray, start: Int, stop: Int, remFlag: Int = 1) =
        nativeHrStage(hr, activity, start, stop, remFlag)

    /**
     * The three raw sleep-score components of libreadiness `calculate_sleep_score`
     * (each 0..1): duration, bed-time and a WASO factor.
     */
    data class ScoreParts(val duration: Float, val start: Float, val waso: Float) {
        /**
         * Blended 0..100 score. The vendor blend weights live in the Java caller and
         * were not recovered, so this is OUR blend — the raw parts are reported too.
         */
        val score: Int get() = ((0.6f * duration + 0.2f * start + 0.2f * waso) * 100f).toInt()
    }

    fun sleepScore(sleepMinutes: Int, age: Int, wasoMinutes: Int, wasoCount: Int, startHour: Float):
            ScoreParts? = nativeSleepScore(sleepMinutes, age, wasoMinutes, wasoCount, startHour)
        ?.let { ScoreParts(it[0], it[1], it[2]) }
}
