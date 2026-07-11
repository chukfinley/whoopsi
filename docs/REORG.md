# Repository Layout (reorganized 2026-07-11)

The tree was flattened-out from a cluttered root (~60 loose screenshots, HARs,
DBs, scratch docs) and mixed top-level dirs into logical buckets. **Nothing was
deleted** — only moved. Reference paths in code, docs and `.gitignore` were
updated to match.

## Top-level map

| Path | What | Tracked? |
|------|------|----------|
| `apps/app/` | Flutter client (screens, services, Dart sleep engine, on-device model) | yes |
| `apps/ble-sync/` | Android BLE capture app (Kotlin/Compose) | yes |
| `services/donor_server/` | Opt-in donation capture backend (Python + CF worker) | yes |
| `cli/` | Python `whoop` CLI (`pip install -e ./cli`) | yes |
| `tools/` | Traffic/packet analysis scripts, journal dumper | yes |
| `algorithms/` | Python scoring + sleep-staging + RE analysis | yes |
| `firmware/` | Firmware RE toolkit | yes |
| `docs/reports/` | Analysis reports (sleep score, strain, research log) | yes |
| `docs/internal/` | Personal/scratch notes (was at repo root) | **gitignored** |
| `assets/screenshots/` | UI/dashboard screenshots, grouped by topic | **gitignored** (`*.png`) |
| `data/captures/` | HAR/DB capture staging + cloud JSON exports | **gitignored** |
| `research/bevel/` | Decompiled Bevel iOS app + Ghidra workspace (2.9 GB) | **gitignored** |
| `research/work/` | Decompiled official Whoop APK (2.9 GB) | **gitignored** |

## Why some things did NOT move (hard constraints)

These stay at the repo root / flat on purpose — moving them breaks tooling or imports:

- **`cli/`, `tools/`, `algorithms/`, `firmware/` are root siblings.**
  `tools/dump_journal_behaviors.py` reaches `cli/` via `Path(__file__).parent.parent`;
  `firmware/` scripts and `algorithms/data/loader.py` use `parent[.parent]` to find the
  repo root. Nesting them changes that depth.
- **`algorithms/data/`, `algorithms/common/`, `algorithms/algo5_ml/` stay at the top of
  `algorithms/`.** 135 scripts `sys.path.insert(<algorithms/>)` and import them as
  top-level packages (`import data`, `from common ...`). Moving them = repo-wide import rewrite.
- **The ~40 `algorithms/*.py` scripts and the `algoN_*/` dirs stay flat.** Each does
  `sys.path.insert(Path(__file__).parent[.parent])` to reach `algorithms/`; nesting one level
  deeper breaks their core imports. Grouping them is a separate, high-churn task (Phase B).
- **`CLAUDE.md` files (root + `apps/*/`, `algorithms/`) and root `README.md`/`agents.md`
  stay put** — the agent tooling auto-loads them by path.
- **`algorithms/data/raw/whoop_capture.db`** is the real sensor DB (the root copy was a
  download-staging leftover, moved to `data/captures/`).

## Reference fixes applied

- `.gitignore`: `app/…`→`apps/app/…`, `ble-sync/…`→`apps/ble-sync/…`; added
  `research/`, `data/captures/`, `docs/internal/`, `*.log`, `*.pkl`, `*_cache.*`.
- Doc-map links in `CLAUDE.md`/`README.md` repointed to `apps/…`.
- Runtime paths repointed: `export_ondevice.py`/`validate_dart.py`/`dart_runner.dart`
  (`app/assets`→`apps/app/assets`), `bevel_re/resolve_dat.py` (`bevel/`→`research/bevel/`),
  and all `ble-sync/` fallback data paths in `analyze_all.py`, `algo_compare.py`,
  `train_whoop_model.py`, `experiment_runner.py`, `algo5_ml/features.py`, `data/loader.py`.

## Not done yet (optional Phase B)

Grouping the `algorithms/algoN_*/` dirs into `sleep_staging/ daily_scores/ recovery/
experiments/ dead_ends/ reverse_engineering/` requires rewriting ~120 `sys.path`/import
sites. High churn, deferred. Ask if you want it.
