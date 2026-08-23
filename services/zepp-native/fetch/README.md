# fetch — deploy-time asset fetcher

This directory ships **only a script**. No third-party binary is committed to the
repo. `fetch_assets.py` downloads the binaries at deploy time and lays them out
under `../assets/`. Everything under `assets/` is gitignored except
`assets/.gitkeep`, so the vendor and system binaries never enter git history.

## Usage

```bash
python3 fetch/fetch_assets.py            # same as --all
python3 fetch/fetch_assets.py --qemu     # only qemu-aarch64-static
python3 fetch/fetch_assets.py --bionic   # only the bionic sysroot
python3 fetch/fetch_assets.py --libs     # only the Zepp .so + libc++_shared
python3 fetch/fetch_assets.py --all --force   # re-fetch everything from scratch
```

Idempotent: a group is skipped when its outputs already exist and pass a
`file`/ELF check. `--force` re-fetches. The script prints a final summary with
present/missing + `file` type for every expected path, and exits non-zero if a
required asset is missing.

Pinned versions and the sha256 of downloaded archives are recorded in
`ASSETS.lock.json` for reproducible deploys.

## Dependencies

Python stdlib plus these external tools on `PATH`:

- `7z` (p7zip) — unpack GPT / super / apex / apk containers
- `debugfs` (e2fsprogs) — dump files out of ext4 images without root/mount
- `dpkg-deb` — extract the qemu .deb without root
- `apt-get` — resolve + download the qemu .deb (qemu group only)
- `apkmirror-dl` CLI — download the Zepp bundle (libs group only). Uses
  `curl_cffi` TLS-impersonation to clear Cloudflare with no browser. Install:
  `uv tool install --python 3.12 /home/user/git/apkmirror-dl`.

No root is required for any path.

## Asset groups

### 1. qemu — `assets/qemu/extracted/usr/bin/qemu-aarch64-static`

`apt-get download qemu-user-static` fetches the Ubuntu .deb, then
`dpkg-deb -x` extracts it (no root). If a system `qemu-aarch64-static` is
already on `PATH` (e.g. after `apt-get install -y qemu-user-static` in a Docker
image), the script copies that instead and skips the download.
Result is an x86-64 static-PIE ELF.

### 2. bionic — `assets/sysroot/`

An Android bionic runtime laid out as a qemu sysroot, extracted from the Google
`android-34 google_apis arm64-v8a` system image. If
`~/Android/Sdk/system-images/android-34/google_apis/arm64-v8a/system.img`
exists it is reused; otherwise the pinned sys-img zip is downloaded and
sha1-checked.

Pipeline (all no-root):
`system.img` (GPT) → `7z e … 1.super.img` → `7z e … system.img` (inner ext4) →
`debugfs dump com.android.runtime.apex` → `7z e … apex_payload.img` →
`debugfs dump` of `linker64` + `lib64/bionic/{libc,libm,libdl}.so` from the apex
payload and `system/lib64/{liblog,libc++}.so` from the system image.

Final layout (every file is `ELF … ARM aarch64`):

```
assets/sysroot/system/bin/linker64
assets/sysroot/system/lib64/{libc.so,libm.so,libdl.so,liblog.so,libc++.so}
assets/sysroot/apex/com.android.runtime/bin/linker64            (copy)
assets/sysroot/apex/com.android.runtime/lib64/bionic/{libc,libm,libdl}.so (copies)
```

### 3. libs — `assets/libs/`

Vendor `.so` from the Zepp app bundle
(`com.huami.watch.hmwatchmanager`, publisher zepp-inc on APKMirror) plus the
NDK `libc++_shared.so`.

By default the script downloads the **pinned** Zepp release `10.5.1-play` — the
exact build the algorithm was reverse-engineered against (the harness struct
offsets match it; newer builds shift the layout and SIGSEGV). Override with
`--zepp-url <release-page>` for a different build (then re-verify the harness).
It downloads the `.apkm` bundle (base + `split_config.arm64_v8a.apk`) and
extracts these from `lib/arm64-v8a/` inside the arm64 split:

- `libdataProcess.so` (**required**)
- `libreadiness.so`, `libHealthCare.so`, `libJhmSignal.so`,
  `libsleep_regularity.so` (best-effort)

Overrides:

- `--apkm PATH` or `ZEPP_APKM=PATH` — use a local `.apkm`/`.apks`/`.apk`
  bundle instead of downloading.
- `--zepp-url URL` — point at a specific APKMirror `…-release/` page.
- The downloaded bundle is cached under `assets/libs/_cache/` and reused on the
  next run (unless `--force`).

**`libc++_shared.so`**: copied from the local NDK at
`~/Android/Sdk/ndk/*/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so`.
The harness needs this file at runtime. **If no NDK is present at deploy time it
must be shipped from the build stage** — copy it from the build image's NDK into
`assets/libs/libc++_shared.so` before running the harness. The script prints a
warning and continues when no NDK is found.

## Verification status (2026-08-23)

All three groups were **live-verified** end-to-end in the build environment:

- **qemu** — live: `apt-get download` + `dpkg-deb -x` produced an x86-64 ELF.
- **bionic** — live: full `7z`/`debugfs` pipeline from the local SDK system
  image produced all 10 aarch64 ELF targets. (The pinned-zip download path
  shares the same extraction code; the zip is sha1-checked against the index.)
- **libs** — live: `apkmirror-dl` downloaded the current Zepp bundle
  (10.7.3-play, ~229 MB) through Cloudflare and all 5 vendor `.so` plus
  `libc++_shared.so` extracted as aarch64 ELF. Extraction was also verified
  against a separately downloaded bundle (10.5.1-play).

## Pinned references

- Android sys-img index:
  `https://dl.google.com/android/repository/sys-img/google_apis/sys-img2-1.xml`
- Pinned image: `arm64-v8a-34_r14.zip`
  (sha1 `2fe8b46d419a3400e30f31b0152b241b50c8b99f`, 1610393229 bytes)
- qemu: `qemu-user-static` from the Ubuntu `universe` pool (version resolved by
  `apt-get`; recorded in `ASSETS.lock.json`)
- Zepp app: `https://www.apkmirror.com/apk/zepp-inc/amazfit-watch/`
