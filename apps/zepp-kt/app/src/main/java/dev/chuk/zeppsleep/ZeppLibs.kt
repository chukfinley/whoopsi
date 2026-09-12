package dev.chuk.zeppsleep

import android.content.Context
import android.util.Log
import java.io.File
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.zip.ZipInputStream

/**
 * Provides the vendor Zepp `.so` files at runtime.
 *
 * Nothing vendor-owned is committed to this repo or packed into the APK. The libs
 * come from one of:
 *   1. files already in `filesDir/zepp` (e.g. pushed with `adb push` during dev),
 *   2. a download URL (an APK / split APK / APKM / plain zip), read from
 *      `<externalFilesDir>/zepp_libs_url.txt` or [DEFAULT_URL].
 *
 * Downloaded archives are scanned for `lib/arm64-v8a/<name>.so` entries; nested
 * archives (an `.apkm` holds split APKs) are opened one level deep.
 */
object ZeppLibs {

    private const val TAG = "ZeppLibs"

    /** Set this (or drop a `zepp_libs_url.txt`) to let the app fetch the libs itself. */
    const val DEFAULT_URL = ""

    val WANTED = listOf(
        "libdataProcess.so",   // sleep staging (DataProcess / SleepClass / HeartRateClass)
        "libreadiness.so",     // readiness + sleep score
        "libHealthCare.so",    // HRV / RMSSD / SpO2 (optional)
    )

    fun dir(ctx: Context): File = File(ctx.filesDir, "zepp").apply { mkdirs() }

    fun present(ctx: Context): List<String> =
        dir(ctx).listFiles()?.map { it.name }?.sorted() ?: emptyList()

    fun ready(ctx: Context): Boolean = File(dir(ctx), "libdataProcess.so").exists()

    fun urlFromConfig(ctx: Context): String {
        val f = File(ctx.getExternalFilesDir(null), "zepp_libs_url.txt")
        if (f.exists()) return f.readText().trim()
        return DEFAULT_URL
    }

    /** Download + extract the libs. Returns a human-readable status line. */
    fun fetch(ctx: Context, url: String): String {
        if (url.isBlank()) return "no URL configured"
        val out = dir(ctx)
        val tmp = File(ctx.cacheDir, "zepp_dl.bin")
        Log.i(TAG, "downloading $url")
        (URL(url).openConnection() as HttpURLConnection).apply {
            connectTimeout = 30_000
            readTimeout = 120_000
            instanceFollowRedirects = true
            setRequestProperty("User-Agent", "Mozilla/5.0")
        }.inputStream.use { input -> tmp.outputStream().use { input.copyTo(it) } }

        val found = mutableListOf<String>()
        tmp.inputStream().use { extractFrom(it, out, found, depth = 0) }
        tmp.delete()
        found.forEach { patchIfNeeded(File(out, it)) }
        return if (found.isEmpty()) "no arm64 libs found in archive"
        else "extracted ${found.joinToString()}"
    }

    private fun extractFrom(input: InputStream, out: File, found: MutableList<String>, depth: Int) {
        val zis = ZipInputStream(input)
        while (true) {
            val e = zis.nextEntry ?: break
            val name = e.name
            val base = name.substringAfterLast('/')
            when {
                name.startsWith("lib/arm64-v8a/") && base in WANTED -> {
                    File(out, base).outputStream().use { zis.copyTo(it) }
                    found.add(base)
                }
                depth == 0 && name.endsWith(".apk") && name.contains("arm64") -> {
                    // .apkm bundle: the arm64 split holds the native libs
                    val nested = File.createTempFile("split", ".apk")
                    nested.outputStream().use { zis.copyTo(it) }
                    nested.inputStream().use { extractFrom(it, out, found, depth + 1) }
                    nested.delete()
                }
            }
            zis.closeEntry()
        }
    }

    /**
     * Neuter `APPLogPrintf` (file offset 0x29e1c) to an immediate `RET`.
     *
     * The vendor logger dereferences app-internal state that only exists inside the
     * real Zepp process; called from our process it segfaults. It carries no staging
     * math. The patch is byte-guarded (only the exact pinned prologue is touched)
     * and idempotent. Same patch as `services/zepp-native/fetch/fetch_assets.py`.
     */
    fun patchIfNeeded(f: File): Boolean {
        if (!f.name.startsWith("libdataProcess")) return false
        val off = 0x29e1c
        val orig = byteArrayOf(0xfd.toByte(), 0x7b, 0xbc.toByte(), 0xa9.toByte())
        val ret = byteArrayOf(0xc0.toByte(), 0x03, 0x5f, 0xd6.toByte())
        java.io.RandomAccessFile(f, "rw").use { raf ->
            if (raf.length() < off + 4) return false
            val cur = ByteArray(4)
            raf.seek(off.toLong()); raf.readFully(cur)
            if (cur.contentEquals(ret)) return true          // already patched
            if (!cur.contentEquals(orig)) {
                Log.w(TAG, "APPLogPrintf patch site moved — lib version changed?")
                return false
            }
            raf.seek(off.toLong()); raf.write(ret)
        }
        Log.i(TAG, "patched APPLogPrintf in ${f.name}")
        return true
    }
}
