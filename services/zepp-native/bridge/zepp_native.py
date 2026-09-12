"""Python bridge to the native Zepp algorithms.

x86 Python cannot dlopen an arm64 bionic .so, so we run the `zeppd` harness
(an arm64/bionic executable) under qemu-aarch64 and exchange little-endian
binary blobs through temp files. One qemu process per call.

Paths are resolved from env with sane defaults, so the same code runs on the
dev host and inside the Docker image:

    ZEPP_QEMU      path to qemu-aarch64(-static)
    ZEPP_SYSROOT   bionic sysroot (contains system/bin/linker64 + system/lib64)
    ZEPP_LIBDIR    dir with the fetched vendor .so (libdataProcess.so ...)
    ZEPP_HARNESS   path to the zeppd binary
"""
from __future__ import annotations

import os
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent  # services/zepp-native

# stage-code -> label (from ZEPP_INPUT_SPEC.md, verified against SleepMode enum)
MODE_TO_STAGE = {5: "deep", 4: "light", 8: "rem", 7: "awake", 9: "awake", 3: "nonwear"}


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


class ZeppNative:
    def __init__(
        self,
        qemu: str | None = None,
        sysroot: str | None = None,
        libdir: str | None = None,
        harness: str | None = None,
    ):
        self.qemu = qemu or _env(
            "ZEPP_QEMU",
            str(_ROOT / "assets/qemu/extracted/usr/bin/qemu-aarch64-static"),
        )
        self.sysroot = sysroot or _env("ZEPP_SYSROOT", str(_ROOT / "assets/sysroot"))
        self.libdir = libdir or _env("ZEPP_LIBDIR", str(_ROOT / "assets/libs"))
        self.harness = harness or _env("ZEPP_HARNESS", str(_ROOT / "harness/zeppd"))
        # "qemu" (default) or "adb" — run on a real arm64 phone over USB.
        self.transport = _env("ZEPP_TRANSPORT", "qemu")
        self.device_dir = _env("ZEPP_DEVICE_DIR", "/data/local/tmp/zepp")

    # -- low level ----------------------------------------------------------
    def _run(self, op: str, payload: bytes) -> bytes:
        if self.transport == "adb":
            return self._run_adb(op, payload)
        return self._run_qemu(op, payload)

    def _run_adb(self, op: str, payload: bytes) -> bytes:
        """Run the harness on a USB-connected arm64 Android phone (no emulation).

        The phone has a real bionic runtime, so the vendor .so runs unpatched and
        exactly as it does inside the Zepp app. Assets are pushed once (see
        `push_assets`).
        """
        with tempfile.NamedTemporaryFile(suffix=".in", delete=False) as fi:
            fi.write(payload)
            in_path = fi.name
        out_path = in_path + ".out"
        dev = self.device_dir
        try:
            subprocess.run(["adb", "push", in_path, f"{dev}/in.bin"],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            cmd = (f"cd {dev} && LD_LIBRARY_PATH=. ZEPP_LIBDIR=. "
                   f"./zeppd {op} in.bin out.bin; echo rc=$?")
            r = subprocess.run(["adb", "shell", cmd], check=True, capture_output=True, text=True)
            if "rc=0" not in r.stdout:
                raise RuntimeError(f"zeppd on device failed: {r.stdout.strip()} {r.stderr.strip()}")
            subprocess.run(["adb", "pull", f"{dev}/out.bin", out_path],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(out_path, "rb") as f:
                return f.read()
        finally:
            for p in (in_path, out_path):
                try:
                    os.unlink(p)
                except OSError:
                    pass

    def push_assets(self) -> None:
        """Copy harness + vendor libs to the phone (idempotent)."""
        subprocess.run(["adb", "shell", "mkdir", "-p", self.device_dir], check=True)
        files = [self.harness] + [str(p) for p in Path(self.libdir).glob("*.so")]
        subprocess.run(["adb", "push", *files, self.device_dir + "/"],
                       check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["adb", "shell", "chmod", "755", f"{self.device_dir}/zeppd"], check=True)

    def _run_qemu(self, op: str, payload: bytes) -> bytes:
        with tempfile.NamedTemporaryFile(suffix=".in", delete=False) as fi:
            fi.write(payload)
            in_path = fi.name
        out_path = in_path + ".out"
        # bionic libs live in <sysroot>/system/lib64 and <sysroot>/system/bin
        lib64 = f"{self.sysroot}/system/lib64"
        env = dict(
            os.environ,
            ZEPP_LIBDIR=self.libdir,
            LD_LIBRARY_PATH=f"{self.libdir}:{lib64}",
        )
        cmd = [
            self.qemu,
            "-L", self.sysroot,
            "-E", f"ZEPP_LIBDIR={self.libdir}",
            "-E", f"LD_LIBRARY_PATH={self.libdir}:{lib64}",
            self.harness, op, in_path, out_path,
        ]
        try:
            subprocess.run(env=env, args=cmd, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            with open(out_path, "rb") as f:
                return f.read()
        finally:
            for p in (in_path, out_path):
                try:
                    os.unlink(p)
                except OSError:
                    pass

    # -- ops ----------------------------------------------------------------
    def info(self) -> dict[str, bool]:
        """Which algorithm symbols resolved with the currently fetched .so set."""
        out = self._run("info", b"")
        off = 0
        (count,) = struct.unpack_from("<i", out, off); off += 4
        res: dict[str, bool] = {}
        for _ in range(count):
            (nlen,) = struct.unpack_from("<i", out, off); off += 4
            name = out[off:off + nlen].decode(); off += nlen
            (present,) = struct.unpack_from("<i", out, off); off += 4
            res[name] = bool(present)
        return res

    def sleep_full(
        self,
        nights: Sequence[dict],
    ) -> list[dict]:
        """Faithful DataProcess pipeline (initData->initHRData->processData->getData).

        Each night dict: person=(gender,height,weight,age,goal), remflag=int,
        algo_prev/algo_target/algo_next=bytes (7B/min), hr_prev/hr_target=bytes (1B/min).
        Returns per night: {count, today, modes:[int], segments:[(start,stop,mode)]}.
        """
        buf = bytearray()
        buf += struct.pack("<i", len(nights))
        for nt in nights:
            g, h, wt, age, goal = nt["person"]
            buf += struct.pack("<5i", int(g), int(h), int(wt), int(age), int(goal))
            buf += struct.pack("<i", int(nt.get("remflag", 1)))
            for key in ("algo_prev", "algo_target", "algo_next", "hr_prev", "hr_target"):
                b = bytes(nt.get(key) or b"")
                buf += struct.pack("<i", len(b)) + b
        out = self._run("sleep_full", bytes(buf))
        res: list[dict] = []
        off = 0
        (N,) = struct.unpack_from("<i", out, off); off += 4
        for _ in range(N):
            (count, today) = struct.unpack_from("<ii", out, off); off += 8
            modes = list(out[off:off + count]); off += count
            (nseg,) = struct.unpack_from("<i", out, off); off += 4
            segs = []
            for _ in range(nseg):
                s, e, m = struct.unpack_from("<3i", out, off); off += 12
                segs.append((s, e, m))
            res.append({"count": count, "today": today, "modes": modes, "segments": segs})
        return res

    def hr_stage(
        self,
        nights: Sequence[tuple[Sequence[float], Sequence[int], int, int, int]],
    ) -> list[list[int]]:
        """Low-level HeartRateClass::sleep_stage per night.

        nights: list of (hr[floats], activity[ints 0..255], start, stop, rem_flag)
        returns per-night list of per-minute stage codes (map with MODE_TO_STAGE).
        """
        buf = bytearray()
        buf += struct.pack("<i", len(nights))
        for hr, act, start, stop, rem in nights:
            n = len(hr)
            buf += struct.pack("<iiii", n, int(start), int(stop), int(rem))
            buf += struct.pack(f"<{n}d", *[float(x) for x in hr])
            buf += bytes(int(a) & 0xFF for a in act)
        out = self._run("hr_stage", bytes(buf))
        res: list[list[int]] = []
        off = 0
        (N,) = struct.unpack_from("<i", out, off); off += 4
        for _ in range(N):
            (n,) = struct.unpack_from("<i", out, off); off += 4
            res.append(list(out[off:off + n])); off += n
        return res


if __name__ == "__main__":
    import json
    z = ZeppNative()
    print(json.dumps(z.info(), indent=2))
