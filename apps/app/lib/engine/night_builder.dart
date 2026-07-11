/// Top-level on-device pipeline: raw sensor records -> a fully-computed [Night].
///
/// Orchestrates feature extraction, heuristic sleep staging, vitals
/// aggregation, the reverse-engineered Bevel scores, personal rolling
/// baselines, and the energy-bank simulation. Everything runs locally, no
/// cloud. The entry point is [NightBuilder.build], which never throws — short
/// or empty input yields a best-effort [Night] with null scores.
library;

import 'dart:math';

import '../models/night.dart';
import '../models/sensor_record.dart';
import 'baselines.dart';
import 'bevel_formulas.dart';
import 'features.dart';
import 'sleep_model.dart';
import 'sleep_staging.dart';
import 'zepp_staging.dart';

class NightBuilder {
  /// Sleep-staging backend selector.
  ///
  /// DISABLED (2026-06-19): the reverse-engineered Zepp/Amazfit native lib
  /// (`libzeppsleep.so`) was rigorously validated against Whoop ground truth on
  /// 15 nights and produces ZERO stages on Whoop data — its `zepp_run_sleep`
  /// only RLE-passes the band FIRMWARE's per-minute stage codes (algo byte0),
  /// which Whoop never provides; it does not stage from HR/activity/HRV. So we
  /// use the built-in Dart stager (the algo12 port, ~77% 4-stage), which is
  /// what actually produced the accurate results all along. The Zepp .so + FFI
  /// are kept in the tree for documentation/completeness only.
  /// See app/ZEPP_ALGO_INTEGRATION.md + algorithms/algo_zepp/validate_zepp.py.
  static bool useZeppBackend = false;

  /// Build a [Night] from one night's raw [records].
  ///
  /// [history] is the chronological list of previously-computed nights (oldest
  /// first), used for personal baselines, the stress HRV distribution, and the
  /// energy-bank simulation. [userAge] tunes the sleep-score targets.
  ///
  /// Returns a defensively-filled [Night] (never throws). With no usable data
  /// it returns an empty night with null scores.
  static Night build(
    List<SensorRecord> records,
    List<Night> history, {
    int userAge = 30,
  }) {
    final allWindows = extractWindows(records);

    // Over a continuous 24/7 day the staging alone can't tell daytime from sleep
    // (it labels most low-motion time as light sleep). So FIRST isolate the main
    // sleep period by heart rate: sleep HR sits well below daytime HR. Restrict
    // staging to that period; everything else is waking/out-of-bed.
    final windows = _sleepWindows(allWindows);

    // --- Degenerate input: return an empty, null-scored night. ---
    if (windows.length < 3) {
      final now = DateTime.now();
      final startMs = records.isNotEmpty ? records.first.timestamp : now.millisecondsSinceEpoch;
      final endMs = records.isNotEmpty ? records.last.timestamp : startMs;
      return Night(
        date: _localDate(endMs),
        startMs: startMs,
        endMs: endMs,
        segments: const [],
        mins: const StageMinutes(),
      );
    }

    // --- Sleep staging. ---
    // Preference order:
    //   1. The on-device ML model (algo12 port, ~78% 4-stage LONO) when its
    //      asset has been loaded (SleepModel.load() called at startup). It
    //      produces a realistic Deep/REM distribution.
    //   2. The native Zepp backend (DISABLED — see useZeppBackend).
    //   3. The lightweight threshold heuristic (stageNight) as a safety net
    //      when no model asset is bundled / it failed to load.
    final spanStartMs = windows.first.windowStartMs;
    final spanEndMs = windows.last.windowEndMs;
    var segments = const <SleepSegment>[];
    final model = SleepModel.instance;
    if (model != null) {
      final spanRecords = records
          .where((r) => r.timestamp >= spanStartMs && r.timestamp < spanEndMs)
          .toList(growable: false);
      // Guard the ML model: a runtime error must NOT drop the whole night —
      // fall through to the heuristic stager instead (robustness).
      try {
        segments = model.stage(spanRecords, spanStartMs, spanEndMs);
        // Coverage guard: on sparse/clustered sensor data the ML feature
        // windows can be skipped (too few samples), so the model only labels a
        // fraction of the night. If it covers <50% of the in-bed span, fall
        // back to the heuristic (which fills the whole span) — otherwise a real
        // night gets dropped by the repo's <180-min filter. Dense (freshly
        // synced) data covers fully and keeps the accurate ML staging.
        final coveredMin = segments.fold<int>(
            0, (a, s) => a + ((s.endMs - s.startMs) ~/ 60000));
        final spanMin = (spanEndMs - spanStartMs) ~/ 60000;
        if (spanMin > 0 && coveredMin < spanMin * 0.5) {
          segments = const <SleepSegment>[];
        }
      } catch (_) {
        // A model runtime error must not drop the night → heuristic fallback.
        segments = const <SleepSegment>[];
      }
    }
    if (segments.isEmpty && useZeppBackend) {
      segments = stageNightZepp(records, userAge: userAge);
    }
    if (segments.isEmpty) segments = stageNight(windows);
    if (segments.isEmpty) {
      return Night(
        date: _localDate(spanEndMs),
        startMs: spanStartMs,
        endMs: spanEndMs,
        segments: const [],
        mins: const StageMinutes(),
      );
    }

    // The input window can be a whole 24/7 day; the real night is the main
    // sleep BOUT inside it (longest non-Awake run, bridging short awakenings),
    // NOT the full span. Without this a continuous day reads as "12:00→12:00".
    final bout = _mainBout(segments);
    final allSegments = segments;
    segments = _clip(allSegments, bout.$1, bout.$2);
    if (segments.isEmpty) segments = allSegments;
    final mins = _stageMinutes(segments);
    final startMs = bout.$1;
    final endMs = bout.$2;
    final date = _localDate(endMs);

    // Restrict vitals to the in-bed span the stager actually chose.
    final inBedWindows =
        windows.where((w) => w.windowEndMs > startMs && w.windowStartMs < endMs).toList();
    final vitalsWindows = inBedWindows.isNotEmpty ? inBedWindows : windows;

    // --- Vitals. ---
    final sdnnVals = [for (final w in vitalsWindows) if (w.sdnn > 0) w.sdnn];
    final rmssdVals = [for (final w in vitalsWindows) if (w.rmssd > 0) w.rmssd];
    final hrMeanVals = [for (final w in vitalsWindows) if (w.hrMean > 0) w.hrMean];
    final hrMinVals = [for (final w in vitalsWindows) if (w.hrMin > 0) w.hrMin];
    final spo2Vals = [for (final w in vitalsWindows) if (w.spo2Mean > 0) w.spo2Mean];

    final sdnn = _median(sdnnVals);
    final rmssd = _median(rmssdVals);
    final rhr = _percentile(hrMeanVals, 5); // resting HR ~ p5 of mean HR
    final hrn = _median(hrMeanVals); // typical night HR
    final hrMin = hrMinVals.isEmpty ? null : hrMinVals.reduce(min);
    final spo2 = _median(spo2Vals);
    const double? lfhf = null; // not computable simply from this stream
    const double? temp = null; // skin temp not in BLE stream

    // --- Sleep ratios for the sleep score. ---
    final asleepMin = mins.asleep;
    final inBedMin = mins.inBed;
    final asleepRatio = asleepMin / 480.0; // target 8h asleep
    final remRatio = asleepMin > 0 ? mins.rem / asleepMin : null;
    final deepRatio = asleepMin > 0 ? mins.deep / asleepMin : null;
    final efficiency = inBedMin > 0 ? asleepMin / inBedMin : null;
    final continuity = asleepMin > 0 ? _longestAsleepRun(segments) / asleepMin : null;
    // hr_dip: how far night HR dips below... itself isn't useful; express as a
    // relative dip of resting vs typical HR when both are sensible.
    double? hrDip;
    if (rhr != null && hrn != null && hrn > 0 && rhr <= hrn) {
      hrDip = (1.0 - rhr / hrn).clamp(0.0, 1.0);
    }

    final sleep = sleepScore(
      asleepRatio: asleepMin > 0 ? asleepRatio : null,
      hrDip: hrDip,
      remRatio: remRatio,
      deepRatio: deepRatio,
      efficiency: efficiency,
      continuity: continuity,
      age: userAge,
    );
    final sleepForRecovery = sleep ?? 50.0; // neutral if unknown

    // --- Personal baselines from history (sdnn + rhr series). ---
    // Append this night conceptually at the end so baselines use only the past.
    final sdnnSeries = <double?>[for (final n in history) n.sdnn];
    final rhrSeries = <double?>[for (final n in history) n.rhr];
    final idx = history.length; // this night's conceptual index

    final hrvBaseline = rollingMean(sdnnSeries, idx) ?? sdnn ?? 0.0;
    final rhrBaseline = rollingMean(rhrSeries, idx) ?? rhr ?? 0.0;
    final hrvScale = rollingStd(
      sdnnSeries,
      idx,
      globalStdValue: globalStd(sdnnSeries, 5.0),
      floor: 5.0,
    );
    final rhrScale = rollingStd(
      rhrSeries,
      idx,
      globalStdValue: globalStd(rhrSeries, 2.0),
      floor: 2.0,
    );

    // --- Recovery. ---
    double? recovery;
    if (sdnn != null && rhr != null) {
      recovery = recoveryScore(
        sdnn,
        hrvBaseline,
        rhr,
        rhrBaseline,
        sleepForRecovery,
        hrvScale: hrvScale,
        rhrScale: rhrScale,
      );
    }

    // --- Stress. ---
    double? stress;
    String? band;
    if (hrn != null && rhr != null) {
      // HRV distribution = last 30 nights' SDNN, ascending.
      final hrvDist = <double>[
        for (final n in history)
          if (n.sdnn != null) n.sdnn!,
      ];
      final recent = hrvDist.length > 30 ? hrvDist.sublist(hrvDist.length - 30) : hrvDist;
      recent.sort();
      stress = stressScore(hrn, sdnn ?? 0.0, rhr, rhrScale, recent);
      band = stressBand(stress);
    }

    // --- Strain proxy. ---
    // We mostly capture sleep data, so a true day-strain is unreliable (see the
    // Python "strain data limit" finding: corr ~ -0.23, capture bias on active
    // days). We compute a modest 0-21 proxy from how far night HR sits above
    // resting HR; with no daytime activity this stays low (~3-8).
    final strain = _strainProxy(hrn, rhr);

    // --- Energy bank: simulate over history + this night. ---
    final recoveries = <double?>[for (final n in history) n.recovery, recovery];
    final strains = <double?>[for (final n in history) n.strain, strain];
    final energy = simulateEnergy(recoveries, strains);

    return Night(
      date: date,
      startMs: startMs,
      endMs: endMs,
      segments: segments,
      mins: mins,
      recovery: recovery,
      sleep: sleep,
      strain: strain,
      hours: asleepMin / 60.0,
      stress: stress,
      stressBand: band,
      energy: energy,
      sdnn: sdnn,
      rmssd: rmssd,
      rhr: rhr,
      hrn: hrn,
      hrMin: hrMin,
      spo2: spo2,
      lfhf: lfhf,
      temp: temp,
    );
  }

  // -------------------------------------------------------------------------
  // Helpers
  // -------------------------------------------------------------------------

  /// Sum minutes per stage across segments.
  static StageMinutes _stageMinutes(List<SleepSegment> segs) {
    var awake = 0.0, light = 0.0, deep = 0.0, rem = 0.0;
    for (final s in segs) {
      final m = s.minutes;
      switch (s.stage) {
        case kAwake:
          awake += m;
          break;
        case kDeep:
          deep += m;
          break;
        case kRem:
          rem += m;
          break;
        case kLight:
        default:
          light += m;
          break;
      }
    }
    return StageMinutes(awake: awake, light: light, deep: deep, rem: rem);
  }

  /// Isolate the main sleep period from a (possibly 24h) window.
  ///
  /// Low HR alone is NOT enough: a calm, sedentary afternoon (sitting, desk
  /// work) has the SAME low HR and low motion as sleep — validated on real data,
  /// HR/motion magnitude do not separate the two (med HR 54 vs 55, med motion
  /// 0.43 vs 0.42). The only reliable separator is CIRCADIAN timing: the main
  /// sleep happens at night. So we enumerate every low-HR block (bridging brief
  /// HR rises ≤ 30 min) and pick the one with the best
  ///   score = durationHours × circadianWeight(localMidpoint)
  /// rather than simply the longest. An afternoon block scores low (small
  /// weight) and loses to the real night; on a day still in progress with NO
  /// real night it fails the accept gate and we fabricate nothing.
  ///
  /// Day-sleepers are preserved: a long (≥6 h) bout still passes even at an
  /// off-peak hour because duration carries it over the gate.
  static List<WindowFeatures> _sleepWindows(List<WindowFeatures> ws) {
    if (ws.length < 6) return ws;
    final hrs = [for (final w in ws) if (w.hrMean > 0) w.hrMean];
    if (hrs.length < 6) return ws;
    final thr = (_percentile(hrs, 45) ?? 0) + 2.0; // lower ~45% of HR = sleep-ish
    const bridgeMs = 30 * 60 * 1000;
    const minBlockMs = 2 * 60 * 60 * 1000; // a candidate must be ≥ 2h

    // 1. Collect ALL low-HR blocks (start/end window indices), not just the longest.
    final blocks = <(int, int)>[];
    int? curS, curE, lastCand;
    void closeBlock() {
      if (curS != null) blocks.add((curS!, curE!));
      curS = null;
      curE = null;
    }
    for (var i = 0; i < ws.length; i++) {
      final w = ws[i];
      final cand = w.hrMean > 0 && w.hrMean <= thr;
      if (cand) {
        curS ??= i;
        curE = i;
        lastCand = i;
      } else if (curS != null &&
          ws[i].windowStartMs - ws[lastCand!].windowEndMs > bridgeMs) {
        closeBlock();
      }
    }
    closeBlock();

    // 2. Score each ≥2h block by duration × circadian plausibility; keep the best.
    int bestS = -1, bestE = -1;
    double bestScore = -1, bestDurH = 0, bestWeight = 0;
    for (final (s, e) in blocks) {
      final durMs = ws[e].windowEndMs - ws[s].windowStartMs;
      if (durMs < minBlockMs) continue;
      final durH = durMs / (60 * 60 * 1000);
      final midMs = (ws[s].windowStartMs + ws[e].windowEndMs) ~/ 2;
      final weight = _circadianWeight(midMs);
      final score = durH * weight;
      if (score > bestScore) {
        bestScore = score;
        bestS = s;
        bestE = e;
        bestDurH = durH;
        bestWeight = weight;
      }
    }

    // 3. Accept gate. A real night easily clears it (e.g. 8h × 0.9 ≈ 7); a 5h
    // afternoon rest (× ~0.2 ≈ 1) does not. The duration path keeps long
    // day-sleeper bouts. If nothing passes there was no real sleep → return
    // empty so NO night is fabricated for a day still in progress.
    final accept = bestScore >= 2.2 || (bestDurH >= 6.0 && bestWeight >= 0.5);
    if (bestS < 0 || !accept) return const [];
    return ws.sublist(bestS, bestE + 1);
  }

  /// Circadian sleep-plausibility weight in [0, 1] for an epoch-ms instant.
  /// Cosine peaking at ~03:30 local (deepest typical sleep) and bottoming out
  /// mid-afternoon, so a calm afternoon scores far below a calm night.
  static double _circadianWeight(int ms) {
    final dt = DateTime.fromMillisecondsSinceEpoch(ms, isUtc: true).toLocal();
    final h = dt.hour + dt.minute / 60.0;
    return 0.5 * (1.0 + cos((h - 3.5) / 24.0 * 2.0 * pi));
  }

  /// Main sleep bout = the longest span of non-Awake segments, bridging short
  /// awakenings (≤ 45 min). Returns [startMs, endMs]. Falls back to the full
  /// span if nothing is asleep. This is what turns a 24h window into a real night.
  static (int, int) _mainBout(List<SleepSegment> segs) {
    const maxGapMs = 45 * 60 * 1000;
    int bestS = segs.first.startMs, bestE = segs.last.endMs, bestLen = -1;
    int? curS, curE;
    for (final s in segs) {
      if (s.stage != kAwake) {
        curS ??= s.startMs;
        curE = s.endMs;
      } else if (curS != null) {
        // Awake: bridge if short, else close the current bout.
        if (s.endMs - curE! > maxGapMs) {
          if (curE! - curS! > bestLen) {
            bestLen = curE! - curS!;
            bestS = curS!;
            bestE = curE!;
          }
          curS = null;
          curE = null;
        }
      }
    }
    if (curS != null && curE! - curS! > bestLen) {
      bestS = curS!;
      bestE = curE!;
    }
    return (bestS, bestE);
  }

  /// Clip segments to [s, e]; drop or trim those outside.
  static List<SleepSegment> _clip(List<SleepSegment> segs, int s, int e) {
    final out = <SleepSegment>[];
    for (final g in segs) {
      final a = g.startMs < s ? s : g.startMs;
      final b = g.endMs > e ? e : g.endMs;
      if (b > a) out.add(SleepSegment(g.stage, a, b));
    }
    return out;
  }

  /// Longest unbroken asleep (non-Awake) run, in minutes.
  static double _longestAsleepRun(List<SleepSegment> segs) {
    var best = 0.0;
    var cur = 0.0;
    for (final s in segs) {
      if (s.stage == kAwake) {
        cur = 0.0;
      } else {
        cur += s.minutes;
        if (cur > best) best = cur;
      }
    }
    return best;
  }

  /// Strain proxy in [0, 21]. Modest by design — no daytime activity -> ~3-8.
  static double _strainProxy(double? hrn, double? rhr) {
    if (hrn == null || rhr == null) return 3.0;
    final elev = (hrn - rhr).clamp(0.0, 60.0);
    // Map a 0-60 bpm elevation onto a gentle 3..15 band (sleep-only data
    // rarely shows much elevation, so this stays low in practice).
    final strain = 3.0 + elev / 60.0 * 12.0;
    return strain.clamp(0.0, 21.0).toDouble();
  }

  /// Median of a numeric list, null if empty.
  static double? _median(List<double> xs) {
    if (xs.isEmpty) return null;
    final s = [...xs]..sort();
    final mid = s.length ~/ 2;
    if (s.length.isOdd) return s[mid];
    return (s[mid - 1] + s[mid]) / 2.0;
  }

  /// Linear-interpolated [p]-th percentile (0-100) of a list, null if empty.
  static double? _percentile(List<double> xs, double p) {
    if (xs.isEmpty) return null;
    if (xs.length == 1) return xs.first;
    final s = [...xs]..sort();
    final rank = (p / 100.0) * (s.length - 1);
    final lo = rank.floor();
    final hi = rank.ceil();
    if (lo == hi) return s[lo];
    final frac = rank - lo;
    return s[lo] + (s[hi] - s[lo]) * frac;
  }

  /// Local 'YYYY-MM-DD' for an epoch-ms timestamp.
  static String _localDate(int ms) {
    final dt = DateTime.fromMillisecondsSinceEpoch(ms, isUtc: true).toLocal();
    final y = dt.year.toString().padLeft(4, '0');
    final m = dt.month.toString().padLeft(2, '0');
    final d = dt.day.toString().padLeft(2, '0');
    return '$y-$m-$d';
  }
}
