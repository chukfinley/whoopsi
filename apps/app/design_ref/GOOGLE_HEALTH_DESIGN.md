# Google Health (Fitbit / com.fitbit.FitbitMobile) — Extracted Design System

Source of truth: decompiled base APK on `root@claudecode:/root/fitbit_re/xapk/com.fitbit.FitbitMobile.apk`,
decoded with `apktool d -s` → `/tmp/fbdec/res/values/{colors,dimens,styles,fonts}.xml`.
This is the modern **Material 3 (Material You / Expressive)** "Google Health" build — GM3 tokens,
Google Sans typeface, Google-Blue primary, muted Fitbit purple/teal sleep accents.

---

## 1. Color tokens (real hex pulled from `colors.xml`)

### Material 3 system roles (light) — `gm3_sys_color_light_*`
| Role | Token chain | Hex |
|------|-------------|-----|
| primary | `gm3_ref_palette_primary40` | `#0B57D0` (Google Blue) |
| primary container | `primary90` | `#D3E3FD` |
| on primary | white | `#FFFFFF` |
| secondary | `secondary40` | `#00639B` |
| secondary container | `secondary90` | `#C2E7FF` |
| tertiary | `tertiary40` | `#146C2E` (green) |
| tertiary container | `tertiary90` | `#C4EED0` |
| error | `error40` | `#B3261E` |
| surface | `neutral100` | `#FFFFFF` |
| surface container | literal | `#F0F4F9` |
| on surface | `neutral10` | `#1F1F1F` |
| outline | `neutral_variant50` | `#747775` |
| neutral90 / 95 (dividers, tracks) | — | `#E3E3E3` / `#F2F2F2` |

### Fitbit brand accents (`colors.xml`)
| Name | Hex |
|------|-----|
| teal_500 | `#00B0B9` |
| teal_400 | `#007A81` |
| teal_300 | `#00585C` |
| heart icon fill (ic_heart_rate.xml) | `#FA4D61` (coral) |
| premium_bling (gold) | `#E5B15C` |
| neutral_0 (ink) | `#112530` |

### Sleep stage palette (Google Health "muted purple + teal", canonical Fitbit set)
The base values resource references the stage colors by name; the published Google Health sleep
view uses the muted purple/blue/teal/pink set below (matches the live app screenshots — see §5).
| Stage | Hex | Note |
|-------|-----|------|
| Deep | `#3F3D9E` → app uses `#4A4AB8` | deep indigo/purple |
| Light (Core) | `#5C6BC0` → app uses `#5B8DEF` | muted blue |
| REM | `#3FC8D6` → teal/cyan | Fitbit teal `#2BC4D4` |
| Awake | `#F4A26B` / coral | warm pink-orange `#F2935C` |

> We map our `SleepSegment.stage` (0 Awake · 1 Light · 2 Deep · 3 REM) to these.

---

## 2. Shape / corner radii (`dimens.xml`, GM3 shape scale)
| Token | Value |
|-------|-------|
| `gm3_sys_shape_corner_value_small` | 8dp |
| `gm3_sys_shape_corner_value_medium` | 12dp |
| `gm3_sys_shape_corner_value_large` | 16dp |
| `gm3_sys_shape_corner_value_large_increased` | **20dp** |
| `gm3_sys_shape_corner_value_extra_large` | **28dp** |
| `gm3_sys_shape_corner_value_extra_large_increased` | 32dp |
| `dashboard_banner_corner_radius` / `btn_mobile_component_default_corner_radius` | 16dp |

**Mapped to Flutter:** metric cards = 24–28dp (extra-large), inner chips/pills = 12–16dp,
buttons = fully rounded (stadium) per M3 Expressive.

---

## 3. Typography (`fonts.xml`, `styles.xml`)
Google Sans family, two roles:
- **Brand** (`gm3_ref_typeface_brand_*`) → `google_sans` / `google_sans_medium` — used for big numbers,
  display/headline. The hero sleep-duration figure.
- **Plain / Text** (`gm3_ref_typeface_plain_*`) → `google_sans_text` — body, labels.

Type scale present: Display Large/Medium, Headline Large/Medium, Title Large/Medium,
Body Large/Medium, Label Large — **plus `*.Emphasized` variants** (= Material 3 **Expressive**).

**Mapped to Flutter** (Google Sans not bundled → use system/`Roboto`-flex fallback with the same scale +
weights; ready to drop in `GoogleSans` ttf if licensed):
| Role | size / weight |
|------|---------------|
| displayLarge (sleep hours hero) | 57 → app uses 44, w400 |
| headlineMedium (card big number) | 28, w400 |
| titleLarge (card title) | 22, w500 |
| titleMedium / section header | 16, w600 |
| bodyMedium | 14, w400 |
| labelLarge (legend) | 14, w500 |

---

## 4. Surfaces / elevation
- Background: tonal **surface container** `#F0F4F9` (light grey, NOT pure white) — matches the
  "grey background rather than pure white" redesign note.
- Cards: white `#FFFFFF`, **no harsh shadow** — M3 tonal elevation; we use a very soft shadow
  (`0 2 8 rgba(0,0,0,.05)`) + 1px hairline to keep it flat-but-lifted.
- Generous spacing: 16dp screen gutters, 12–16dp inter-card gaps, 20dp inner card padding.

---

## 5. Screen specs (from help.google.com + Android Central redesign coverage + live screenshots)

### Today / Health dashboard tab
- Top app bar: large title (date / "Today"), avatar circle top-right.
- Vertically scrolling list of **rounded metric tiles** (Sleep, Heart rate / Readiness, Steps,
  Recovery). Each tile: color-coded leading icon, label, **big number**, unit, small trend/sparkline.
- Sleep tile is the entry point — tap → Sleep detail.

### Sleep detail (the hero the user loves)
- **Big sleep DURATION** figure at top ("7h 32m") in Google Sans display weight, with date + a
  "time in bed / score" subline.
- **Sleep score** chip/ring (0–100) with qualitative label.
- **Horizontal stacked stage timeline bar** — Deep/Light/REM/Awake, color-coded, proportional widths,
  rounded ends; bedtime → wake labels under it.
- (Optional press-and-hold scrub in the real app; we render the full stacked bar + a stepped hypnogram.)
- **Stage legend**: one row per stage — colored dot, stage name, **minutes (Hh Mm)** + **percentage**.
- "Time in bed" + onset/wake times.

---

## 6. What we built in Flutter (mapping)
| Google Health element | Flutter file |
|-----------------------|--------------|
| M3 color scheme + type + shapes | `lib/theme/google_health_theme.dart` |
| Today dashboard | `lib/ui/screens/today_screen.dart` |
| Sleep detail (duration hero + stacked bar + legend) | `lib/ui/screens/gh_sleep_screen.dart` |
| Metric tile | `lib/widgets/google_health/metric_card.dart` |
| Stacked stage bar | `lib/widgets/google_health/sleep_stage_bar.dart` |
| Stage legend row | `lib/widgets/google_health/stage_legend.dart` |
| Section header | `lib/widgets/google_health/section_header.dart` |
| Sleep score ring | `lib/widgets/google_health/score_ring.dart` |

Hero vector icons pulled to `design_ref/icons/` (`ic_heart_rate.xml` coral `#FA4D61`, `ic_steps.xml`).
