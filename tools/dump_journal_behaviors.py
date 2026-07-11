#!/usr/bin/env python3
"""Dump the full WHOOP Journal behavior catalog in every supported language.

The journal catalog is server-driven: the app fetches it from
    GET journal-service/v1/journals/behaviors
(returns JournalsBehaviorsListResponseDto = {records:[...], total_count}).
Whoop localizes the response via the Accept-Language header, so we loop over
every language the APK ships translations for and dump each one.

Each behavior record (JournalBehaviorTrackerDto) has:
    category, title, question_text, question_type, description,
    magnitude {choices:[{label,value}], interval, min, max, units, type},
    destination, sticky, deprecated, status, time_label, ...

Output (under algorithms/data/journal/ by default):
    behaviors_<lang>.json   raw API response per language
    behaviors.md            combined human-readable catalog (all languages)
    behaviors.csv           flat table (one row per behavior x language)

Reuses cli auth (auto-refreshes the Cognito token) and the app headers that
get past Cloudflare's bot filter (Error 1010).
"""
import csv
import json
import sys
import time
from pathlib import Path

import requests

# make the cli package importable regardless of cwd
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "cli"))
from whoop_cli import auth  # noqa: E402
from whoop_cli.api import API_BASE, APP_HEADERS  # noqa: E402

ENDPOINT = "journal-service/v1/journals/behaviors"           # full catalog (lean)
RICH_ENDPOINT = "journal-service/v1/journals/behaviors/user"  # user's set (rich: question_type, magnitude)

# Languages the APK ships strings for (aapt2 dump resources base.apk).
# Server falls back to English for anything it doesn't localize; duplicates
# get flagged in the summary so you can see what Whoop actually translates.
LANGUAGES = ["en", "de", "fr", "es", "it", "pt", "ru", "ar", "id"]

OUT_DIR = REPO / "algorithms" / "data" / "journal"


def fetch(lang: str, token: str) -> dict | None:
    headers = {
        "Authorization": f"Bearer {token}",
        "x-whoop-time-zone": time.strftime("%Z") or "UTC",
        "Accept": "application/json",
        "Accept-Language": lang,
        **APP_HEADERS,
    }
    r = requests.get(f"{API_BASE}/{ENDPOINT}", headers=headers, timeout=30)
    if r.status_code != 200:
        print(f"  [{lang}] HTTP {r.status_code}: {r.text[:160]}", file=sys.stderr)
        return None
    return r.json()


def records_of(data: dict) -> list:
    if isinstance(data, dict):
        return data.get("records", data.get("behaviors", []))
    return data if isinstance(data, list) else []


def fetch_rich(token: str) -> dict:
    """The lean catalog omits question_type/magnitude. The /user endpoint carries
    them but only for the currently-selected behaviors — merge what we can."""
    headers = {
        "Authorization": f"Bearer {token}",
        "x-whoop-time-zone": "UTC",
        "Accept": "application/json",
        "Accept-Language": "en",
        **APP_HEADERS,
    }
    r = requests.get(f"{API_BASE}/{RICH_ENDPOINT}", headers=headers, timeout=30)
    if r.status_code != 200:
        return {}
    return {x.get("id"): x for x in records_of(r.json()) if x.get("id") is not None}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    token = auth.get_token()["access_token"]

    per_lang = {}
    for lang in LANGUAGES:
        data = fetch(lang, token)
        if data is None:
            continue
        recs = records_of(data)
        (OUT_DIR / f"behaviors_{lang}.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False)
        )
        per_lang[lang] = {r.get("id"): r for r in recs if r.get("id") is not None}
        print(f"  [{lang}] {len(recs)} behaviors")
        time.sleep(0.3)

    if "en" not in per_lang:
        print("No English catalog fetched — aborting merge.", file=sys.stderr)
        sys.exit(1)

    base = per_lang["en"]
    rich = fetch_rich(token)  # {id: {question_type, magnitude, time_label, ...}}

    # Drop languages that are pure English fallbacks (Whoop doesn't localize them).
    real_langs, fallback_langs = ["en"], []
    for l in [x for x in per_lang if x != "en"]:
        localized = sum(1 for bid, r in base.items()
                        if per_lang[l].get(bid, {}).get("title") != r.get("title"))
        (real_langs if localized > len(base) * 0.2 else fallback_langs).append(l)
    print(f"  localized: {real_langs} | english-fallback (dropped): {fallback_langs}")

    def qtype(bid):
        return (rich.get(bid) or {}).get("question_type")

    def options(bid):
        mag = (rich.get(bid) or {}).get("magnitude") or {}
        choices = mag.get("choices") or []
        if choices:
            return ", ".join(f"{c.get('label')}={c.get('value')}" for c in choices)
        if mag:
            return (f"scale {mag.get('minimum_inclusive')}-{mag.get('maximum_inclusive')} "
                    f"{mag.get('units') or ''} step {mag.get('interval')}").strip()
        qt = qtype(bid)
        return "Yes / No" if qt in ("YES_NO", "TOGGLE") else ""

    # ---- CSV: one row per behavior ----
    csv_path = OUT_DIR / "behaviors.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        head = ["id", "internal_name", "category", "question_type", "answer_options"]
        for l in real_langs:
            head += [f"title_{l}", f"question_{l}"]
        w.writerow(head)
        for bid, r in sorted(base.items(), key=lambda kv: (str(kv[1].get("category")), str(kv[1].get("title")))):
            row = [bid, r.get("internal_name"), r.get("category"), qtype(bid), options(bid)]
            for l in real_langs:
                lr = per_lang[l].get(bid, {})
                row += [lr.get("title"), lr.get("question_text")]
            w.writerow(row)

    # ---- Markdown: grouped by category ----
    by_cat = {}
    for bid, r in base.items():
        by_cat.setdefault(r.get("category") or "(uncategorized)", []).append((bid, r))

    md = ["# WHOOP Journal — Full Behavior Catalog", ""]
    md.append(f"Live from `GET {ENDPOINT}` · **{len(base)}** behaviors in "
              f"**{len(by_cat)}** categories.")
    md.append(f"Localized languages: {', '.join(real_langs)} "
              f"(ru/ar/id fall back to English — Whoop does not translate the journal for those).")
    md.append("")
    md.append("Answer format comes from the richer `/behaviors/user` endpoint and is only "
              "known for currently-tracked behaviors; the rest are Yes/No by default.")
    md.append("")
    for cat in sorted(by_cat):
        md.append(f"## {cat}  ({len(by_cat[cat])})")
        md.append("")
        md.append("| # | title (en) | question (en) | " + " | ".join(real_langs[1:]) + " | answer |")
        md.append("|---|------------|---------------|" + "|".join(["---"] * len(real_langs[1:])) + "|--------|")
        for bid, r in sorted(by_cat[cat], key=lambda kv: str(kv[1].get("title"))):
            cells = [str(bid), r.get("title") or "", (r.get("question_text") or "").replace("|", "\\|")]
            for l in real_langs[1:]:
                cells.append((per_lang[l].get(bid, {}).get("title") or "").replace("|", "\\|"))
            cells.append(options(bid) or "—")
            md.append("| " + " | ".join(cells) + " |")
        md.append("")
    (OUT_DIR / "behaviors.md").write_text("\n".join(md))

    print(f"\nDone. {len(base)} behaviors, {len(by_cat)} categories -> {OUT_DIR}")
    print("  behaviors.md   (catalog by category, all localized langs)")
    print("  behaviors.csv  (flat table)")
    print("  behaviors_<lang>.json  (raw per language, all 9)")


if __name__ == "__main__":
    main()
