#!/usr/bin/env python3
"""
fetch_assets.py — deploy-time asset fetcher for the zepp-native service.

LEGAL DESIGN: this repository ships ONLY this script. No third-party binary is
committed. At deploy time the script downloads and lays out the binaries it
needs into ``services/zepp-native/assets/``. Everything under ``assets/`` is
gitignored (except ``assets/.gitkeep``).

Three asset groups:

  1. qemu    -> assets/qemu/extracted/usr/bin/qemu-aarch64-static
               (Ubuntu qemu-user-static .deb, extracted without root)

  2. bionic  -> assets/sysroot/...  (Android bionic runtime as a qemu sysroot)
               from the Google android-34 google_apis arm64-v8a system image

  3. libs    -> assets/libs/...  (Zepp vendor .so + NDK libc++_shared.so)
               .so from the Zepp/Amazfit APKMirror bundle + NDK libc++_shared

Idempotent: a group is skipped when its outputs already exist and pass an ELF /
``file`` check, unless ``--force`` is given.

Dependencies: Python stdlib, ``curl_cffi`` (only for the APKMirror download —
also usable via the ``apkmirror-dl`` CLI), and the external tools ``7z``,
``debugfs``, ``dpkg-deb`` (and ``apt-get`` for the qemu download path). No root
is required for any of the manual paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

FETCH_DIR = Path(__file__).resolve().parent
SERVICE_DIR = FETCH_DIR.parent
ASSETS = SERVICE_DIR / "assets"
LOCK_FILE = FETCH_DIR / "ASSETS.lock.json"

QEMU_DIR = ASSETS / "qemu"
QEMU_EXTRACT = QEMU_DIR / "extracted"
QEMU_BIN = QEMU_EXTRACT / "usr" / "bin" / "qemu-aarch64-static"

SYSROOT = ASSETS / "sysroot"
BIONIC_WORK = ASSETS / "bionic_work"

LIBS = ASSETS / "libs"
LIBS_CACHE = LIBS / "_cache"

# --------------------------------------------------------------------------- #
# Pinned versions / URLs (verified 2026-08-23)
# --------------------------------------------------------------------------- #

# Android system image (android-34, google_apis, arm64-v8a). Pinned revision
# r14. The index that lists this file:
#   https://dl.google.com/android/repository/sys-img/google_apis/sys-img2-1.xml
SYSIMG_URL = (
    "https://dl.google.com/android/repository/sys-img/google_apis/"
    "arm64-v8a-34_r14.zip"
)
SYSIMG_SIZE = 1610393229
SYSIMG_SHA1 = "2fe8b46d419a3400e30f31b0152b241b50c8b99f"  # from the index XML

# A local Android SDK copy of the same image is reused when present.
LOCAL_SDK_SYSIMG = (
    Path.home()
    / "Android/Sdk/system-images/android-34/google_apis/arm64-v8a/system.img"
)

# Zepp / Amazfit APKMirror app (publisher zepp-inc, package
# com.huami.watch.hmwatchmanager). The bundle is a .apkm (zip of base +
# split_config.arm64_v8a.apk). Version drifts over time; override with
# --zepp-url (a specific -release/ page) or --apkm (a local bundle).
ZEPP_APP_URL = "https://www.apkmirror.com/apk/zepp-inc/amazfit-watch/"
ZEPP_SEARCH = "Zepp"            # search term used to resolve the newest release
ZEPP_APP_PATH = "/zepp-inc/amazfit-watch/"  # filter search hits to the right app

# PINNED to the exact build the algorithm was reverse-engineered against.
# The harness (struct offsets in SLEEPINFO_LAYOUT.md, HeartRateClass object
# layout) matches THIS build. Newer builds (e.g. 10.7.3) shift the internal
# layout and SIGSEGV — always keep this pin in lock-step with the RE. On an
# intentional version bump, re-run the RE playbook (algorithms/algo_zepp/
# REVERSE_ENGINEERING.md) and re-verify sleep_full before changing this.
ZEPP_VERSION = "10.5.1-play"
ZEPP_RELEASE_URL = ZEPP_APP_URL + "zepp-10-5-1-play-release/"

# --- interop patch for libdataProcess.so (pinned build 10.5.1-play) -----------
# The pristine vendor lib contains one function that null-derefs under our
# qemu/bionic emulation (no real Android runtime behind it). It is not part of
# the staging math -- neutering it to an immediate RET makes the lib runnable and
# reproduces the reverse-engineered build byte-for-byte (validated: 52.7% 4-stage,
# unchanged results). Offset is file-relative and specific to this build; a
# version bump requires re-finding the site (search .text for the prologue that
# precedes the crash). See harness/SLEEPINFO_LAYOUT.md.
ZEPP_PATCH_OFFSET = 0x29E1C
ZEPP_PATCH_FROM = bytes.fromhex("fd7bbca9")  # stp x29,x30,[sp,#-0x40]!  (prologue)
ZEPP_PATCH_TO = bytes.fromhex("c0035fd6")    # ret

# The vendor .so we want out of lib/arm64-v8a/. Only libdataProcess is required.
ZEPP_LIBS_REQUIRED = ["libdataProcess.so"]
ZEPP_LIBS_OPTIONAL = [
    "libreadiness.so",
    "libHealthCare.so",
    "libJhmSignal.so",
    "libsleep_regularity.so",
]

# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def log(msg: str) -> None:
    print(f"[fetch] {msg}", flush=True)


def run(cmd, **kw) -> subprocess.CompletedProcess:
    """Run a command, raising on failure unless check=False."""
    check = kw.pop("check", True)
    quiet = kw.pop("quiet", False)
    if not quiet:
        printable = cmd if isinstance(cmd, str) else " ".join(map(str, cmd))
        log(f"$ {printable}")
    return subprocess.run(
        cmd,
        shell=isinstance(cmd, str),
        check=check,
        text=True,
        capture_output=True,
        **kw,
    )


def need_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        sys.exit(f"[fetch] ERROR: required tool '{name}' not found on PATH")
    return path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_type(path: Path) -> str:
    if not path.exists():
        return "MISSING"
    try:
        return run(["file", "-b", str(path)], quiet=True).stdout.strip()
    except Exception as exc:  # pragma: no cover
        return f"file? {exc}"


def is_aarch64_elf(path: Path) -> bool:
    return path.exists() and "aarch64" in file_type(path).lower()


def is_x86_64_elf(path: Path) -> bool:
    t = file_type(path).lower()
    return path.exists() and "elf" in t and ("x86-64" in t or "x86_64" in t)


def download(url: str, dest: Path, expect_sha1: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    if expect_sha1:
        got = sha1_file(tmp)
        if got != expect_sha1:
            tmp.unlink(missing_ok=True)
            sys.exit(f"[fetch] ERROR: sha1 mismatch for {url}\n  want {expect_sha1}\n  got  {got}")
    tmp.replace(dest)
    log(f"saved {dest} ({dest.stat().st_size} bytes)")


# --------------------------------------------------------------------------- #
# Lock file
# --------------------------------------------------------------------------- #


def load_lock() -> dict:
    if LOCK_FILE.exists():
        try:
            return json.loads(LOCK_FILE.read_text())
        except Exception:
            pass
    return {}


def save_lock(lock: dict) -> None:
    LOCK_FILE.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    log(f"updated {LOCK_FILE.name}")


# =========================================================================== #
# GROUP 1 — qemu-aarch64-static
# =========================================================================== #


def qemu_outputs_ok() -> bool:
    return is_x86_64_elf(QEMU_BIN)


def fetch_qemu(lock: dict, force: bool) -> None:
    log("=== group: qemu ===")

    # A system qemu-aarch64-static (e.g. inside a Docker image after
    # `apt-get install -y qemu-user-static`) is good enough — reuse it.
    system_qemu = shutil.which("qemu-aarch64-static")
    if system_qemu and not force:
        log(f"system qemu-aarch64-static present at {system_qemu} -- linking into assets")
        QEMU_BIN.parent.mkdir(parents=True, exist_ok=True)
        if QEMU_BIN.exists() or QEMU_BIN.is_symlink():
            QEMU_BIN.unlink()
        shutil.copy2(system_qemu, QEMU_BIN)
        os.chmod(QEMU_BIN, 0o755)
        lock.setdefault("qemu", {})["source"] = f"system:{system_qemu}"
        return

    if qemu_outputs_ok() and not force:
        log("qemu-aarch64-static already present and valid -- skip")
        return

    need_tool("dpkg-deb")
    QEMU_DIR.mkdir(parents=True, exist_ok=True)

    # Get the .deb. Prefer `apt-get download` (resolves the current pinned URL
    # from the configured mirror); fall back to any cached .deb in QEMU_DIR.
    deb = None
    existing = sorted(QEMU_DIR.glob("qemu-user-static_*.deb"))
    if existing and not force:
        deb = existing[0]
        log(f"reusing cached deb {deb.name}")
    else:
        if shutil.which("apt-get"):
            # apt-get download drops the .deb in CWD -> run it inside QEMU_DIR.
            res = run(["apt-get", "download", "qemu-user-static"], cwd=str(QEMU_DIR), check=False)
            if res.returncode != 0:
                log(f"apt-get download failed: {res.stderr.strip()[:300]}")
            debs = sorted(QEMU_DIR.glob("qemu-user-static_*.deb"))
            if debs:
                deb = debs[0]
        if deb is None:
            sys.exit("[fetch] ERROR: could not obtain qemu-user-static .deb "
                     "(apt-get download failed and no cached .deb). "
                     "Place a qemu-user-static_*.deb in assets/qemu/ manually.")

    # Extract without root.
    if QEMU_EXTRACT.exists() and force:
        shutil.rmtree(QEMU_EXTRACT)
    QEMU_EXTRACT.mkdir(parents=True, exist_ok=True)
    run(["dpkg-deb", "-x", str(deb), str(QEMU_EXTRACT)])

    if not is_x86_64_elf(QEMU_BIN):
        sys.exit(f"[fetch] ERROR: {QEMU_BIN} missing or not an x86-64 ELF after extract")
    os.chmod(QEMU_BIN, 0o755)

    lock.setdefault("qemu", {}).update(
        {
            "deb": deb.name,
            "deb_sha256": sha256_file(deb),
            "source": "apt-get download qemu-user-static",
        }
    )
    log("qemu OK")


# =========================================================================== #
# GROUP 2 — Android bionic runtime -> qemu sysroot
# =========================================================================== #

BIONIC_TARGETS = {
    SYSROOT / "system/bin/linker64": None,
    SYSROOT / "system/lib64/libc.so": None,
    SYSROOT / "system/lib64/libm.so": None,
    SYSROOT / "system/lib64/libdl.so": None,
    SYSROOT / "system/lib64/liblog.so": None,
    SYSROOT / "system/lib64/libc++.so": None,
    SYSROOT / "apex/com.android.runtime/bin/linker64": None,
    SYSROOT / "apex/com.android.runtime/lib64/bionic/libc.so": None,
    SYSROOT / "apex/com.android.runtime/lib64/bionic/libm.so": None,
    SYSROOT / "apex/com.android.runtime/lib64/bionic/libdl.so": None,
}


def bionic_outputs_ok() -> bool:
    return all(is_aarch64_elf(p) for p in BIONIC_TARGETS)


def _7z_extract(archive: Path, member: str, out_dir: Path) -> Path:
    """7z e <archive> -o<out_dir> <member>; return the extracted path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    run(["7z", "e", "-y", str(archive), f"-o{out_dir}", member])
    got = out_dir / Path(member).name
    if not got.exists():
        sys.exit(f"[fetch] ERROR: 7z did not produce {got} from {archive}")
    return got


def _debugfs_dump(image: Path, src: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    # debugfs writes 'dest' relative to CWD; use an absolute dest.
    res = run(["debugfs", "-R", f"dump {src} {dest}", str(image)], check=False)
    if not dest.exists() or dest.stat().st_size == 0:
        sys.exit(f"[fetch] ERROR: debugfs dump {src} from {image} failed\n{res.stderr}")


def _locate_gpt_system_img(force: bool) -> Path:
    """Return the GPT-wrapped system.img (local SDK copy or freshly downloaded)."""
    if LOCAL_SDK_SYSIMG.exists() and not force:
        log(f"reusing local SDK system image {LOCAL_SDK_SYSIMG}")
        return LOCAL_SDK_SYSIMG

    # Download + unzip the sys-img zip. It unpacks to a dir 'arm64-v8a/'
    # containing system.img (the GPT wrapper) + ramdisk/vendor.
    need_tool("7z")
    BIONIC_WORK.mkdir(parents=True, exist_ok=True)
    zip_path = BIONIC_WORK / Path(SYSIMG_URL).name
    if not (zip_path.exists() and sha1_file(zip_path) == SYSIMG_SHA1) or force:
        download(SYSIMG_URL, zip_path, expect_sha1=SYSIMG_SHA1)
    # Extract system.img out of the zip (path arm64-v8a/system.img).
    run(["7z", "e", "-y", str(zip_path), f"-o{BIONIC_WORK}", "arm64-v8a/system.img"])
    got = BIONIC_WORK / "system.img"
    if not got.exists():
        sys.exit("[fetch] ERROR: system.img not found inside sys-img zip")
    return got


def fetch_bionic(lock: dict, force: bool) -> None:
    log("=== group: bionic ===")
    if bionic_outputs_ok() and not force:
        log("sysroot already present and all targets aarch64 ELF -- skip")
        return

    need_tool("7z")
    need_tool("debugfs")

    if force and SYSROOT.exists():
        shutil.rmtree(SYSROOT)
    BIONIC_WORK.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=str(BIONIC_WORK), prefix="work_") as td:
        work = Path(td)

        gpt_img = _locate_gpt_system_img(force)

        # GPT wrapper -> 1.super.img
        super_img = _7z_extract(gpt_img, "1.super.img", work)
        # super (lpimg) -> inner ext4 system.img
        ext4_system = _7z_extract(super_img, "system.img", work)
        if "ext" not in file_type(ext4_system).lower():
            sys.exit(f"[fetch] ERROR: inner system.img is not ext (got {file_type(ext4_system)})")

        # Pull the runtime apex out of the ext4 system image.
        runtime_apex = work / "runtime.apex"
        _debugfs_dump(ext4_system, "/system/apex/com.android.runtime.apex", runtime_apex)

        # apex -> apex_payload.img (ext4)
        apex_payload = _7z_extract(runtime_apex, "apex_payload.img", work)

        SYSROOT.mkdir(parents=True, exist_ok=True)
        (SYSROOT / "system/bin").mkdir(parents=True, exist_ok=True)
        (SYSROOT / "system/lib64").mkdir(parents=True, exist_ok=True)

        # linker64 + bionic libs from the apex payload.
        _debugfs_dump(apex_payload, "/bin/linker64", SYSROOT / "system/bin/linker64")
        for lib in ("libc.so", "libm.so", "libdl.so"):
            _debugfs_dump(apex_payload, f"/lib64/bionic/{lib}", SYSROOT / "system/lib64" / lib)

        # liblog + libc++ from the system image itself.
        for lib in ("liblog.so", "libc++.so"):
            _debugfs_dump(ext4_system, f"/system/lib64/{lib}", SYSROOT / "system/lib64" / lib)

        # apex mirror layout (copies).
        apex_bin = SYSROOT / "apex/com.android.runtime/bin"
        apex_lib = SYSROOT / "apex/com.android.runtime/lib64/bionic"
        apex_bin.mkdir(parents=True, exist_ok=True)
        apex_lib.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SYSROOT / "system/bin/linker64", apex_bin / "linker64")
        for lib in ("libc.so", "libm.so", "libdl.so"):
            shutil.copy2(SYSROOT / "system/lib64" / lib, apex_lib / lib)

    bad = [str(p) for p in BIONIC_TARGETS if not is_aarch64_elf(p)]
    if bad:
        sys.exit("[fetch] ERROR: bionic targets not aarch64 ELF:\n  " + "\n  ".join(bad))

    src = "local-sdk" if (LOCAL_SDK_SYSIMG.exists() and not force) else SYSIMG_URL
    lock.setdefault("bionic", {}).update(
        {
            "sysimg_url": SYSIMG_URL,
            "sysimg_sha1": SYSIMG_SHA1,
            "sysimg_revision": "android-34;google_apis;arm64-v8a r14",
            "source": src,
        }
    )
    log("bionic OK")


# =========================================================================== #
# GROUP 3 — Zepp vendor .so + NDK libc++_shared.so
# =========================================================================== #


def _find_ndk_libcxx() -> Path | None:
    base = Path.home() / "Android/Sdk/ndk"
    if not base.exists():
        return None
    cands = sorted(
        base.glob(
            "*/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/"
            "aarch64-linux-android/libc++_shared.so"
        )
    )
    return cands[-1] if cands else None


def libs_outputs_ok() -> bool:
    required = [LIBS / n for n in ZEPP_LIBS_REQUIRED] + [LIBS / "libc++_shared.so"]
    return all(is_aarch64_elf(p) for p in required)


def _obtain_zepp_bundle(zepp_url: str, apkm_path: Path | None, force: bool) -> Path | None:
    """Return a path to a Zepp .apkm/.apks/.apk bundle, or None if unavailable."""
    if apkm_path:
        if not apkm_path.exists():
            sys.exit(f"[fetch] ERROR: --apkm {apkm_path} does not exist")
        log(f"using supplied bundle {apkm_path}")
        return apkm_path

    # An env override, then a cache.
    env = os.environ.get("ZEPP_APKM")
    if env and Path(env).exists():
        log(f"using ZEPP_APKM={env}")
        return Path(env)

    LIBS_CACHE.mkdir(parents=True, exist_ok=True)
    cached = sorted(LIBS_CACHE.glob("*.apk*"))
    if cached and not force:
        log(f"reusing cached bundle {cached[0].name}")
        return cached[0]

    # Live download via the apkmirror-dl CLI (curl_cffi TLS-impersonation,
    # clears Cloudflare with no browser).
    cli = shutil.which("apkmirror-dl")
    if not cli:
        log("apkmirror-dl CLI not found; cannot live-download the Zepp bundle")
        return None

    # Resolve a concrete '-release/' page. A page given via --zepp-url that
    # already is a release is used directly; otherwise resolve the newest
    # release via search (the app page itself is not directly downloadable).
    release_url = zepp_url
    if "-release" not in release_url:
        log(f"resolving newest Zepp release via search '{ZEPP_SEARCH}'")
        sres = run([cli, "--timeout", "60", "search", ZEPP_SEARCH, "--json"], check=False, quiet=True)
        if sres.returncode != 0:
            log(f"apkmirror-dl search failed: {sres.stderr.strip()[:300]}")
            return None
        try:
            hits = json.loads(sres.stdout)
        except Exception:
            hits = []
        release_url = None
        for h in hits:
            u = h.get("url", "")
            if ZEPP_APP_PATH in u and "-release" in u:
                release_url = u
                break
        if not release_url:
            log("could not resolve a Zepp release URL from search results")
            return None
        log(f"resolved release {release_url}")

    log(f"downloading Zepp bundle via apkmirror-dl from {release_url}")
    res = run([cli, "--timeout", "300", "download", release_url, "-i", "0", "-o", str(LIBS_CACHE)],
              check=False)
    if res.returncode != 0:
        log(f"apkmirror-dl download failed: {res.stderr.strip()[:400]}")
        return None
    got = sorted(LIBS_CACHE.glob("*.apk*"), key=lambda p: p.stat().st_mtime)
    return got[-1] if got else None


def _patch_libdataprocess(path: Path) -> str:
    """Neuter the emulation-incompatible function -> RET. Idempotent + guarded.

    Returns a short status string. Only patches the exact pinned build; on any
    byte mismatch it leaves the file alone and warns (wrong version)."""
    b = bytearray(path.read_bytes())
    o = ZEPP_PATCH_OFFSET
    cur = bytes(b[o:o + 4])
    if cur == ZEPP_PATCH_TO:
        return "already patched"
    if cur != ZEPP_PATCH_FROM:
        log(f"WARNING: libdataProcess patch site {hex(o)} has {cur.hex()} "
            f"(expected {ZEPP_PATCH_FROM.hex()}); NOT patching -- wrong build? "
            f"the harness may SIGSEGV. Re-run the RE for this version.")
        return f"skipped (unexpected bytes {cur.hex()})"
    b[o:o + 4] = ZEPP_PATCH_TO
    path.write_bytes(b)
    log(f"patched libdataProcess.so @ {hex(o)}: {ZEPP_PATCH_FROM.hex()} -> {ZEPP_PATCH_TO.hex()} (RET)")
    return "patched"


def _extract_so_from_bundle(bundle: Path, lock: dict) -> None:
    """Pull the arm64-v8a vendor .so out of a bundle (.apkm/.apks/.apk)."""
    need_tool("7z")
    LIBS.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=str(LIBS), prefix="_work_") as td:
        work = Path(td)
        # List members of the bundle.
        listing = run(["7z", "l", "-slt", str(bundle)], quiet=True).stdout

        # If it's an app bundle, find the arm64 split; else the bundle itself
        # is the APK to read.
        arch_apk: Path
        if "split_config.arm64_v8a.apk" in listing:
            run(["7z", "e", "-y", str(bundle), f"-o{work}", "split_config.arm64_v8a.apk"],
                quiet=False)
            arch_apk = work / "split_config.arm64_v8a.apk"
        elif "base.apk" in listing:
            # bundle with only base carrying libs
            run(["7z", "e", "-y", str(bundle), f"-o{work}", "base.apk"], quiet=False)
            arch_apk = work / "base.apk"
        else:
            arch_apk = bundle  # a plain .apk

        want = ZEPP_LIBS_REQUIRED + ZEPP_LIBS_OPTIONAL
        found = {}
        for so in want:
            member = f"lib/arm64-v8a/{so}"
            res = run(["7z", "e", "-y", str(arch_apk), f"-o{work}", member], check=False, quiet=True)
            out = work / so
            if out.exists() and is_aarch64_elf(out):
                shutil.copy2(out, LIBS / so)
                if so == "libdataProcess.so":
                    status = _patch_libdataprocess(LIBS / so)
                    lock.setdefault("libs", {})["libdataProcess_patch"] = status
                found[so] = sha256_file(LIBS / so)
                log(f"extracted {so} ({file_type(LIBS / so)})")
            elif so in ZEPP_LIBS_REQUIRED:
                sys.exit(f"[fetch] ERROR: required lib {so} not found in {arch_apk.name}")
            else:
                log(f"optional lib {so} not present -- skip")

        lock.setdefault("libs", {}).update(
            {"bundle": bundle.name, "extracted": found}
        )


def fetch_libs(lock: dict, force: bool, zepp_url: str, apkm_path: Path | None) -> None:
    log("=== group: libs ===")
    LIBS.mkdir(parents=True, exist_ok=True)

    # NDK libc++_shared.so (always try -- harness needs it).
    dest_cxx = LIBS / "libc++_shared.so"
    if not is_aarch64_elf(dest_cxx) or force:
        ndk_cxx = _find_ndk_libcxx()
        if ndk_cxx:
            shutil.copy2(ndk_cxx, dest_cxx)
            log(f"copied NDK libc++_shared.so from {ndk_cxx}")
            lock.setdefault("libs", {})["libcxx_shared_source"] = str(ndk_cxx)
        else:
            log("WARNING: no NDK found -> libc++_shared.so must be shipped from the "
                "build stage (see README)")
    else:
        log("libc++_shared.so already present -- skip")

    # Vendor .so from the Zepp bundle.
    need_vendor = force or not all(is_aarch64_elf(LIBS / n) for n in ZEPP_LIBS_REQUIRED)
    if not need_vendor:
        log("vendor .so already present -- skip")
        return

    bundle = _obtain_zepp_bundle(zepp_url, apkm_path, force)
    if bundle is None:
        log("WARNING: Zepp bundle unavailable (download blocked / no cache). "
            "Vendor .so NOT fetched. Supply --apkm PATH or set ZEPP_APKM.")
        return
    _extract_so_from_bundle(bundle, lock)


# =========================================================================== #
# Summary
# =========================================================================== #


def print_summary() -> int:
    print("\n" + "=" * 72)
    print("ASSET SUMMARY")
    print("=" * 72)

    rows: list[tuple[str, Path, bool]] = []

    def add(path: Path, want_aarch64: bool):
        ok = is_aarch64_elf(path) if want_aarch64 else is_x86_64_elf(path)
        rows.append((("aarch64" if want_aarch64 else "x86-64"), path, ok))

    add(QEMU_BIN, want_aarch64=False)
    for p in BIONIC_TARGETS:
        add(p, want_aarch64=True)
    for n in ZEPP_LIBS_REQUIRED + ZEPP_LIBS_OPTIONAL + ["libc++_shared.so"]:
        add(LIBS / n, want_aarch64=True)

    missing_required = 0
    optional_names = set(ZEPP_LIBS_OPTIONAL)
    for want, path, ok in rows:
        rel = path.relative_to(SERVICE_DIR)
        status = "OK   " if ok else ("miss " if path.exists() else "ABSENT")
        ftype = file_type(path)
        print(f"  [{status}] {rel}")
        print(f"           {ftype}")
        if not ok and path.name not in optional_names:
            missing_required += 1

    print("-" * 72)
    if missing_required:
        print(f"RESULT: {missing_required} required asset(s) missing/invalid")
    else:
        print("RESULT: all required assets present and correct")
    print("=" * 72)
    return missing_required


# =========================================================================== #
# CLI
# =========================================================================== #


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch third-party assets for zepp-native.")
    ap.add_argument("--qemu", action="store_true", help="fetch qemu-aarch64-static")
    ap.add_argument("--bionic", action="store_true", help="fetch Android bionic sysroot")
    ap.add_argument("--libs", action="store_true", help="fetch Zepp vendor .so + libc++_shared")
    ap.add_argument("--all", action="store_true", help="fetch everything (default)")
    ap.add_argument("--force", action="store_true", help="re-fetch even if outputs exist")
    ap.add_argument("--zepp-url", default=ZEPP_RELEASE_URL,
                    help=f"APKMirror release URL for Zepp (default pins {ZEPP_VERSION}, "
                         f"matching the RE'd algorithm build)")
    ap.add_argument("--apkm", type=Path, default=None,
                    help="use a local Zepp .apkm/.apks/.apk instead of downloading")
    args = ap.parse_args()

    do_all = args.all or not (args.qemu or args.bionic or args.libs)
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / ".gitkeep").touch()

    lock = load_lock()
    lock["_generated_by"] = "fetch_assets.py"

    if do_all or args.qemu:
        fetch_qemu(lock, args.force)
    if do_all or args.bionic:
        fetch_bionic(lock, args.force)
    if do_all or args.libs:
        fetch_libs(lock, args.force, args.zepp_url, args.apkm)

    save_lock(lock)
    missing = print_summary()
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
