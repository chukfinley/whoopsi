#!/bin/bash
# whoop_ble_capture.sh — Periodically pull btsnoop_hci.log from rooted Galaxy A70 and import into unified DB
# Runs on the HOST computer, uses adb + su to copy logs off the phone.

# ── Configuration ────────────────────────────────────────────────────────────
DEVICE_ID="R58M62AJVDF"
INTERVAL=60                     # seconds between pulls (1 min — btsnoop rotates at 65K pkts, fills in ~12 min during sync)
DB_PATH="/home/user/git/whoop/algorithms/data/raw/whoop_unified.db"
PARSER="/home/user/git/whoop/tools/parse_hci.py"
LOG_FILE="/home/user/git/whoop/tools/ble_capture.log"
TMP_DIR="/tmp/whoop_btsnoop"

# Remote paths on the phone
REMOTE_DIR="/data/misc/bluetooth/logs"
REMOTE_STAGING="/sdcard"

# ── Globals ──────────────────────────────────────────────────────────────────
LAST_MD5_CURRENT=""
LAST_MD5_LAST=""
RUNNING=true

# ── Helpers ──────────────────────────────────────────────────────────────────
log() {
    local ts
    ts="$(date '+%Y-%m-%d %H:%M:%S')"
    echo "[$ts] $*" | tee -a "$LOG_FILE"
}

log_error() {
    log "ERROR: $*"
}

log_warn() {
    log "WARN: $*"
}

cleanup() {
    log "Received shutdown signal, cleaning up..."
    rm -rf "$TMP_DIR"
    RUNNING=false
    exit 0
}

trap cleanup SIGTERM SIGINT

adb_cmd() {
    adb -s "$DEVICE_ID" "$@" 2>&1
}

# Check that the phone is reachable via adb
check_device() {
    local state
    state="$(adb_cmd get-state 2>&1)"
    if [[ "$state" != "device" ]]; then
        return 1
    fi
    return 0
}

# Pull a single btsnoop file from the phone.
# Args: $1 = remote filename (e.g. btsnoop_hci.log), $2 = local dest path
pull_btsnoop_file() {
    local remote_name="$1"
    local local_path="$2"
    local staging_path="${REMOTE_STAGING}/${remote_name}"

    # Copy from protected dir to sdcard via su
    local cp_out
    cp_out="$(adb_cmd shell "su -c 'cp ${REMOTE_DIR}/${remote_name} ${staging_path}'" 2>&1)"
    if [[ $? -ne 0 ]]; then
        # File may not exist (e.g. .last before first rotation)
        return 1
    fi

    # Pull from sdcard to local tmp
    adb_cmd pull "$staging_path" "$local_path" >/dev/null 2>&1
    if [[ $? -ne 0 ]]; then
        return 1
    fi

    # Clean up staging copy on phone
    adb_cmd shell "rm -f ${staging_path}" >/dev/null 2>&1
    return 0
}

# ── Main loop ────────────────────────────────────────────────────────────────
main() {
    log "=== whoop_ble_capture started (interval=${INTERVAL}s, device=${DEVICE_ID}) ==="
    mkdir -p "$TMP_DIR"

    while $RUNNING; do
        # 1. Check device connectivity
        if ! check_device; then
            log_warn "Device ${DEVICE_ID} not connected, retrying in ${INTERVAL}s"
            sleep "$INTERVAL" &
            wait $!
            continue
        fi

        local pulled_current=false
        local pulled_last=false
        local files_to_import=()

        # 2. Pull btsnoop_hci.log
        local local_current="${TMP_DIR}/btsnoop_hci.log"
        if pull_btsnoop_file "btsnoop_hci.log" "$local_current"; then
            pulled_current=true
        else
            log_warn "Could not pull btsnoop_hci.log"
        fi

        # 3. Pull btsnoop_hci.log.last (rotated file)
        local local_last="${TMP_DIR}/btsnoop_hci.log.last"
        if pull_btsnoop_file "btsnoop_hci.log.last" "$local_last"; then
            pulled_last=true
        else
            # Not an error — file doesn't exist before first rotation
            :
        fi

        # 4. Check md5sums to detect changes
        local md5_current="" md5_last=""

        if $pulled_current; then
            md5_current="$(md5sum "$local_current" 2>/dev/null | awk '{print $1}')"
            if [[ "$md5_current" != "$LAST_MD5_CURRENT" ]]; then
                files_to_import+=("$local_current")
                LAST_MD5_CURRENT="$md5_current"
            fi
        fi

        if $pulled_last; then
            md5_last="$(md5sum "$local_last" 2>/dev/null | awk '{print $1}')"
            if [[ "$md5_last" != "$LAST_MD5_LAST" ]]; then
                files_to_import+=("$local_last")
                LAST_MD5_LAST="$md5_last"
            fi
        fi

        # 5. Import if any files changed
        if [[ ${#files_to_import[@]} -eq 0 ]]; then
            if $pulled_current; then
                log "No changes since last pull, skipping import"
            fi
        else
            log "Importing ${#files_to_import[@]} file(s)..."
            local import_out
            import_out="$(python3 "$PARSER" --input "${files_to_import[@]}" --output "$DB_PATH" 2>&1)"
            local rc=$?
            if [[ $rc -eq 0 ]]; then
                # Try to extract record count from parser output
                local count
                count="$(echo "$import_out" | grep -oP '\d+(?=\s*(records?|rows?|packets?|inserted|imported))' | tail -1)"
                if [[ -n "$count" ]]; then
                    log "Import OK: ${count} records (files: ${files_to_import[*]##*/})"
                else
                    log "Import OK (files: ${files_to_import[*]##*/})"
                fi
                # Log full output at debug level
                if [[ -n "$import_out" ]]; then
                    echo "$import_out" >> "$LOG_FILE"
                fi
            else
                log_error "Import failed (exit $rc): $import_out"
            fi
        fi

        # 6. Clean up pulled files
        rm -f "${TMP_DIR}/btsnoop_hci.log" "${TMP_DIR}/btsnoop_hci.log.last"

        # 7. Sleep until next cycle (backgrounded so trap can interrupt)
        sleep "$INTERVAL" &
        wait $!
    done
}

main
