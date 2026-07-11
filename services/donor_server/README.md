# WHOOP Data-Donor Build

Opt-in data-donation build of the official WHOOP app. Real WHOOP users install it
voluntarily; it mirrors the raw sensor upload traffic (and JSON responses) to a
collection server so we can train better sleep/recovery ML models.

## How it works

```
WHOOP band ──BLE──> official WHOOP app (patched)
                         │  Frida Gadget hooks SSL_write / SSL_read in libssl.so
                         │  = raw HTTP/2 plaintext BEFORE TLS encryption
                         ▼
                 donor.js  ──local backup /files/donor/*.bin
                         └──HTTP POST /donate──> collection server (server.py)
                                                       │
                                    tools/decode_h2_traffic.py  (same wire format)
                                                       ▼
                                    algorithms/data/raw/whoop_unified.db  (training)
```

Capture is at the **native SSL layer**, so it is immune to Java obfuscation and
survives WHOOP app updates. No root needed on the donor's phone — the Frida
Gadget runs inside the app's own process.

## Build the APK

```bash
cd work/whoop_apk
./build_donor_apk.sh https://YOUR-SERVER/donate
# -> dist/whoop-donor.apk   (signed universal APK, side-loadable)
```

Rebuild with a fresh WHOOP APK when WHOOP updates:
1. Download new bundle (`.apkm`) from APKMirror.
2. `apktool d -f bundle/base.apk -o base_full`
3. Re-apply the 3 patches (or keep `base_full` patched and just refresh dex):
   - manifest `extractNativeLibs="true"`
   - `smali/com/whoop/donor/Boot.smali`
   - one `invoke-static ... Boot->init` line at top of `WhoopApplication.onCreate`
4. `./build_donor_apk.sh https://YOUR-SERVER/donate`

## Run the collection server

```bash
cd donor_server
uvicorn server:app --host 0.0.0.0 --port 8787
# POST /donate  {device, dir, ts, b64}
# GET  /stats   -> per-donor byte counts
```

Data lands in `donor_server/data/<device>/`:
- `UP.stream.bin` / `DN.stream.bin` — rolling raw HTTP/2 streams
- `<ts>_<dir>.bin` — individual blobs
- `manifest.json` — last_seen, total_bytes

Decode + import into the training DB with the existing pipeline
(`tools/decode_h2_traffic.py`, `tools/import_traffic_to_db.py`).

## Distribution / consent

- Ship as a clearly-labeled **opt-in donor build**; users install knowingly to donate data.
- **In-app consent gate (built in):** on first launch the app shows a consent dialog
  (`com.whoop.donor.Boot.consentGate` from `MainActivity.onCreate`). The frida gadget /
  capture is **only loaded after the user taps "Zustimmen"** — decline = no capture, and the
  choice is remembered in SharedPreferences (`whoop_donor`). Uninstall stops everything.
- Device IDs are random and local — no WHOOP account identifiers are sent by donor.js.
- **Auth tokens:** raw blobs are HTTP/2 wire bytes; Bearer/JWT/Cognito tokens sit in
  HPACK-compressed headers and can't be stripped on-device. Decode server-side, run
  `sanitize.py`, then delete the raw blobs so nothing identifying is kept at rest.
- **Money-risk note:** collecting other users' health data centrally = GDPR Art. 9
  (special-category data). You become the controller. Consent screen ✓ (built) — still add a
  short privacy notice + deletion contact before wide distribution to keep it a bastel project
  and not a fine/legal exposure.
```
