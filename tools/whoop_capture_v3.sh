#!/system/bin/sh
# Whoop HTTPS Traffic Capture — v3 (force-stop on stale)
#
# v3 fixes: Instead of re-injecting into the same PID (which breaks
# eternalized hooks), force-stop the Whoop app on stale capture.
# Android restarts it automatically (BLE service), giving a fresh PID
# for clean injection.
#
# Also: longer stale threshold (2h instead of 30min) since the Whoop
# app only syncs every few hours. And: skip stale check if injection
# is recent (< stale threshold) to avoid killing a working injection
# before it gets a chance to capture traffic.

LOG="/data/local/tmp/whoop_capture_boot.log"
FRIDA_SERVER="/data/local/tmp/frida-server"
FRIDA_INJECT="/data/local/tmp/frida-inject"
CAPTURE_SCRIPT="/data/local/tmp/whoop_capture.js"
TRAFFIC_DIR="/data/local/tmp/whoop_traffic"
WHOOP_PKG="com.whoop.android"

CHECK_INTERVAL=300       # check every 5 min (was 2 min — too aggressive)
STALE_THRESHOLD=7200     # 2 hours (was 30 min — app syncs every few hours)
INJECT_COOLDOWN=7200     # don't force-stop within 2h of last injection
PIDFILE="/data/local/tmp/whoop_capture.pid"

LAST_INJECT_TIME=0
LAST_INJECTED_PID=""

log_msg() {
    echo "$(date) — $1" >> "$LOG"
}

# Kill previous instance if running
if [ -f "$PIDFILE" ]; then
    OLD_PID=$(cat "$PIDFILE")
    if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
        log_msg "Killing previous instance (PID $OLD_PID)"
        kill -9 "$OLD_PID" 2>/dev/null
        # Also kill its children (sleep processes)
        pkill -9 -P "$OLD_PID" 2>/dev/null
        sleep 1
    fi
fi
echo $$ > "$PIDFILE"

ensure_frida_server() {
    if ! pidof frida-server > /dev/null 2>&1; then
        log_msg "frida-server not running, starting"
        killall frida-server 2>/dev/null
        sleep 1
        "$FRIDA_SERVER" -D &
        sleep 3
        log_msg "frida-server started (PID $(pidof frida-server))"
    fi
}

inject_whoop() {
    local pid="$1"

    # Skip if we already injected this PID
    if [ "$pid" = "$LAST_INJECTED_PID" ]; then
        log_msg "Already injected PID $pid, skipping (force-stop to get new PID if stale)"
        return 0
    fi

    ensure_frida_server
    log_msg "Injecting into Whoop PID $pid"
    "$FRIDA_INJECT" -p "$pid" -s "$CAPTURE_SCRIPT" -e >> "$LOG" 2>&1
    local rc=$?
    log_msg "Injection done (exit code $rc)"

    if [ $rc -ne 0 ]; then
        log_msg "Injection FAILED — restarting frida-server and retrying"
        killall frida-server 2>/dev/null
        sleep 2
        "$FRIDA_SERVER" -D &
        sleep 3
        log_msg "frida-server restarted (PID $(pidof frida-server))"
        "$FRIDA_INJECT" -p "$pid" -s "$CAPTURE_SCRIPT" -e >> "$LOG" 2>&1
        rc=$?
        log_msg "Retry injection done (exit code $rc)"
    fi

    if [ $rc -eq 0 ]; then
        LAST_INJECT_TIME=$(date +%s)
        LAST_INJECTED_PID="$pid"
    fi

    return $rc
}

get_newest_bin_age() {
    local newest
    newest=$(find "$TRAFFIC_DIR" -name "*.bin" -maxdepth 1 -printf '%T@\n' 2>/dev/null | sort -rn | head -1)
    if [ -z "$newest" ]; then
        echo 999999
        return
    fi
    local now file_ts
    now=$(date +%s)
    file_ts=$(printf "%.0f" "$newest")
    echo $(( now - file_ts ))
}

# --- Main ---

log_msg "=== Whoop capture v3 starting (force-stop strategy, ${CHECK_INTERVAL}s check, ${STALE_THRESHOLD}s stale, ${INJECT_COOLDOWN}s cooldown) ==="

# Wait for boot
while [ "$(getprop sys.boot_completed)" != "1" ]; do
    sleep 5
done
log_msg "Boot completed"

sleep 60
log_msg "Post-boot wait done"

mkdir -p "$TRAFFIC_DIR"
chmod 777 "$TRAFFIC_DIR"

# Start frida-server
killall frida-server 2>/dev/null
sleep 1
"$FRIDA_SERVER" -D &
log_msg "frida-server started (PID $!)"
sleep 3

# Wait for Whoop app (up to 10 min)
ATTEMPTS=0
WHOOP_PID=""
while [ $ATTEMPTS -lt 60 ]; do
    WHOOP_PID=$(pidof "$WHOOP_PKG" 2>/dev/null)
    if [ -n "$WHOOP_PID" ]; then
        log_msg "Whoop app found (PID $WHOOP_PID)"
        break
    fi
    ATTEMPTS=$((ATTEMPTS + 1))
    sleep 10
done

if [ -z "$WHOOP_PID" ]; then
    log_msg "Whoop app not running, launching"
    am start -n "$WHOOP_PKG/com.whoop.ui.home.redesign.view.MainActivity" 2>/dev/null
    sleep 15
    WHOOP_PID=$(pidof "$WHOOP_PKG" 2>/dev/null)
fi

if [ -z "$WHOOP_PID" ]; then
    log_msg "WARNING: Whoop app not found, will keep trying in monitor loop"
else
    inject_whoop "$WHOOP_PID"
fi

FORCE_STOP_COUNT=0

# Monitor loop — runs forever
while true; do
    sleep $CHECK_INTERVAL

    NEW_PID=$(pidof "$WHOOP_PKG" 2>/dev/null)

    # App not running — launch it, wait, inject
    if [ -z "$NEW_PID" ]; then
        log_msg "Whoop app not running — launching"
        am start -n "$WHOOP_PKG/com.whoop.ui.home.redesign.view.MainActivity" 2>/dev/null
        sleep 15
        NEW_PID=$(pidof "$WHOOP_PKG" 2>/dev/null)
        if [ -z "$NEW_PID" ]; then
            log_msg "Still not running, will retry next cycle"
            continue
        fi
        log_msg "Whoop app launched (PID $NEW_PID)"
        WHOOP_PID="$NEW_PID"
        sleep 5
        inject_whoop "$WHOOP_PID"
        continue
    fi

    # App restarted (new PID) — inject fresh
    if [ "$NEW_PID" != "$WHOOP_PID" ]; then
        log_msg "Whoop PID changed ($WHOOP_PID -> $NEW_PID)"
        WHOOP_PID="$NEW_PID"
        sleep 5
        inject_whoop "$WHOOP_PID"
        continue
    fi

    # Same PID — check if capture is stale
    BIN_AGE=$(get_newest_bin_age)

    # Don't act if we injected recently (give it time to capture)
    NOW=$(date +%s)
    SINCE_INJECT=$(( NOW - LAST_INJECT_TIME ))
    if [ "$SINCE_INJECT" -lt "$INJECT_COOLDOWN" ]; then
        # Still in cooldown — just log periodically
        if [ $(( SINCE_INJECT % 1800 )) -lt "$CHECK_INTERVAL" ]; then
            log_msg "Cooldown: ${SINCE_INJECT}s since injection, bin age ${BIN_AGE}s (waiting for traffic)"
        fi
        continue
    fi

    # Past cooldown AND stale → force-stop the app to get fresh PID
    if [ "$BIN_AGE" -gt "$STALE_THRESHOLD" ]; then
        FORCE_STOP_COUNT=$((FORCE_STOP_COUNT + 1))
        log_msg "STALE #$FORCE_STOP_COUNT: bin age ${BIN_AGE}s > ${STALE_THRESHOLD}s, force-stopping Whoop app (PID $WHOOP_PID)"

        # Force-stop gives a clean slate — no double-injection issues
        am force-stop "$WHOOP_PKG" 2>/dev/null
        LAST_INJECTED_PID=""  # reset so we can inject the new PID
        sleep 20

        # Android should restart it (BLE service), but launch if needed
        NEW_PID=$(pidof "$WHOOP_PKG" 2>/dev/null)
        if [ -z "$NEW_PID" ]; then
            log_msg "App didn't auto-restart, launching manually"
            am start -n "$WHOOP_PKG/com.whoop.ui.home.redesign.view.MainActivity" 2>/dev/null
            sleep 15
            NEW_PID=$(pidof "$WHOOP_PKG" 2>/dev/null)
        fi

        if [ -n "$NEW_PID" ]; then
            log_msg "Whoop restarted (PID $NEW_PID)"
            WHOOP_PID="$NEW_PID"
            sleep 5
            inject_whoop "$WHOOP_PID"
        else
            log_msg "WARNING: Whoop app didn't restart after force-stop"
        fi
    fi
done
