#!/usr/bin/env bash
# Fetch vendor assets on first start (idempotent), then serve the API.
set -e
cd /app

# bionic sysroot + Zepp .so are NOT baked into the image — fetch them now if missing.
if [ ! -f "$ZEPP_SYSROOT/system/bin/linker64" ] || [ ! -f "$ZEPP_LIBDIR/libdataProcess.so" ]; then
  echo "[entrypoint] fetching vendor assets (bionic runtime + Zepp .so)..."
  python3 fetch/fetch_assets.py --bionic --libs || {
    echo "[entrypoint] WARNING: asset fetch failed; /sleep will not work until assets are present." >&2
  }
fi

echo "[entrypoint] native algos available:"
python3 bridge/zepp_native.py 2>/dev/null || echo "  (harness/qemu not ready)"

exec uvicorn api.app:app --host 0.0.0.0 --port 8000
