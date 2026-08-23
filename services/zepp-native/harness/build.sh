#!/usr/bin/env bash
# Cross-compile the aarch64 (bionic) harness with the Android NDK.
# Output: zeppd  — an Android/bionic arm64 executable, run under qemu-aarch64.
set -euo pipefail
HERE="$(CDPATH= cd "$(dirname "$0")" && pwd)"

# Find an NDK: env override, then common locations.
NDK="${ANDROID_NDK:-}"
if [[ -z "$NDK" ]]; then
  for c in "$HOME"/Android/Sdk/ndk/*; do [[ -d "$c" ]] && NDK="$c"; done
fi
[[ -n "$NDK" && -d "$NDK" ]] || { echo "no NDK found (set ANDROID_NDK)"; exit 1; }
echo "using NDK: $NDK"

CXX="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android24-clang++"
[[ -x "$CXX" ]] || { echo "no clang++ at $CXX"; exit 1; }

# Dynamic libc++_shared (shipped alongside the vendor .so in ZEPP_LIBDIR).
CDPATH= cd "$HERE"
"$CXX" -O2 -std=c++17 -fPIE -pie -o zeppd zeppd.cpp -ldl
echo "built: $HERE/zeppd"
file zeppd 2>/dev/null || true
