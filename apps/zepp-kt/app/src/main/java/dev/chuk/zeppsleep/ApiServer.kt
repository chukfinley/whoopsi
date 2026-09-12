package dev.chuk.zeppsleep

import android.content.Context
import android.util.Log
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.net.ServerSocket
import java.net.Socket
import kotlin.concurrent.thread

/**
 * Tiny HTTP API so a host script can drive the phone over `adb forward tcp:8787 tcp:8787`:
 *
 *   GET  /info    -> {"libs": [...], "symbols": {...}}
 *   POST /sleep   -> body = the nights JSON, response = SleepRunner results JSON
 *
 * No framework, no dependencies — one thread per connection, localhost only in practice.
 */
class ApiServer(private val ctx: Context, private val port: Int = 8787) {

    private var server: ServerSocket? = null

    fun start() {
        thread(isDaemon = true, name = "zepp-api") {
            try {
                val s = ServerSocket(port)
                server = s
                Log.i("ApiServer", "listening on $port")
                while (!s.isClosed) {
                    val c = s.accept()
                    thread(isDaemon = true) { handle(c) }
                }
            } catch (e: Exception) {
                Log.e("ApiServer", "server died", e)
            }
        }
    }

    fun stop() {
        try { server?.close() } catch (_: Exception) {}
    }

    private fun handle(sock: Socket): Unit = sock.use { s ->
        val input = BufferedInputStream(s.getInputStream())
        val head = ByteArrayOutputStream()
        var last4 = 0
        while (true) {
            val b = input.read()
            if (b < 0) return
            head.write(b)
            last4 = (last4 shl 8) or b
            if (last4 == 0x0D0A0D0A) break
        }
        val headText = head.toString("UTF-8")
        val requestLine = headText.lineSequence().first().trim()
        val path = requestLine.split(" ").getOrElse(1) { "/" }
        val length = Regex("(?i)content-length:\\s*(\\d+)").find(headText)?.groupValues?.get(1)?.toInt() ?: 0
        val body = ByteArray(length)
        var read = 0
        while (read < length) {
            val r = input.read(body, read, length - read)
            if (r < 0) break
            read += r
        }

        val reply = try {
            when {
                path.startsWith("/info") -> info()
                path.startsWith("/sleep") -> sleep(String(body, Charsets.UTF_8))
                else -> """{"error":"unknown path"}"""
            }
        } catch (e: Exception) {
            Log.e("ApiServer", "request failed", e)
            """{"error":${org.json.JSONObject.quote(e.toString())}}"""
        }

        val bytes = reply.toByteArray()
        s.getOutputStream().apply {
            write(("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n" +
                    "Content-Length: ${bytes.size}\r\nConnection: close\r\n\r\n").toByteArray())
            write(bytes)
            flush()
        }
        return
    }

    private fun info(): String {
        val syms = if (ZeppLibs.ready(ctx)) ZeppNative.open(ZeppLibs.dir(ctx).absolutePath) else emptyMap()
        val o = org.json.JSONObject()
        o.put("libs", org.json.JSONArray(ZeppLibs.present(ctx)))
        o.put("symbols", org.json.JSONObject(syms.mapValues { it.value }))
        return o.toString()
    }

    private fun sleep(body: String): String {
        if (!ZeppLibs.ready(ctx)) return """{"error":"vendor libs missing"}"""
        ZeppNative.open(ZeppLibs.dir(ctx).absolutePath)
        val results = Night.parseList(body).mapNotNull { SleepRunner.run(it) }
        return SleepRunner.toJson(results)
    }
}
