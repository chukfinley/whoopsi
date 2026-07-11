#!/system/bin/sh
# Watchdog for whoop_capture_v3.sh
# Checks every 10 min if v3 is still alive. If not, restarts it.
# Deployed to: /data/adb/service.d/whoop_watchdog.sh

PIDFILE="/data/local/tmp/whoop_capture.pid"
V3_SCRIPT="/data/local/tmp/whoop_capture_v3.sh"
LOG="/data/local/tmp/whoop_capture_boot.log"

# Wait for boot + let v3 start first
while [ "$(getprop sys.boot_completed)" != "1" ]; do sleep 5; done
sleep 120

while true; do
    sleep 600  # 10 min

    ALIVE=0
    if [ -f "$PIDFILE" ]; then
        PID=$(cat "$PIDFILE")
        if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
            ALIVE=1
        fi
    fi

    if [ "$ALIVE" -eq 0 ]; then
        echo "$(date) — WATCHDOG: v3 not running, restarting" >> "$LOG"
        nohup "$V3_SCRIPT" > /dev/null 2>&1 &
    fi
done
