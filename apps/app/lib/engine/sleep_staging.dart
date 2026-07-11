/// On-device sleep stager — a LIGHTWEIGHT THRESHOLD/GATE HEURISTIC.
///
/// IMPORTANT: This is *not* the 76.9%-accuracy Python ML model (`algo12_seq`).
/// It is a hand-tuned, deterministic port of the documented algo12 separators:
/// per-night z-scoring of HR/HRV/motion features plus a gate cascade
/// (Awake -> REM -> Deep -> Light) with time-of-night biasing. It runs purely
/// on-device with no model file, trading accuracy for zero dependencies.
///
/// Design notes that mirror the Python findings:
///  - Accel "movement burst" features are dead ends (AUC ~0.5); we lean on
///    gyro variability + HR/HRV variability + per-night z-scoring instead.
///  - REM is biased toward the LATE half of the night (autonomic activation),
///    Deep toward the EARLY half.
///
/// Stage ints: 0=Awake, 1=Light, 2=Deep, 3=REM.
library;

import 'dart:math';

import '../models/night.dart';
import 'features.dart';

// Stage constants (match SleepSegment.stage / StageMinutes ordering).
const int kAwake = 0;
const int kLight = 1;
const int kDeep = 2;
const int kRem = 3;

/// Internal per-window working state during staging.
class _W {
  final WindowFeatures f;
  int stage = kLight;
  _W(this.f);
}

/// Mean of a list, 0.0 if empty.
double _mean(List<double> xs) {
  if (xs.isEmpty) return 0.0;
  var s = 0.0;
  for (final x in xs) {
    s += x;
  }
  return s / xs.length;
}

/// Population std, 0.0 if < 2 points.
double _std(List<double> xs, double m) {
  if (xs.length < 2) return 0.0;
  var acc = 0.0;
  for (final x in xs) {
    final d = x - m;
    acc += d * d;
  }
  final v = acc / xs.length;
  return v > 0 ? sqrt(v) : 0.0;
}

/// Z-score helper: returns 0 when std is ~0 (no spread -> no signal).
double _z(double x, double m, double s) => s > 1e-9 ? (x - m) / s : 0.0;

/// Stage one night of [windows] into contiguous [SleepSegment]s.
///
/// Returns an empty list if there is not enough data to identify a sleep span.
List<SleepSegment> stageNight(List<WindowFeatures> windows) {
  if (windows.length < 3) return const [];

  // --- 1. Detect the in-bed span: trim leading/trailing awake windows. ---
  // "Awake" at the edges = high movement AND/OR elevated HR relative to the
  // night's calmer middle. We use absolute-ish heuristics on raw features for
  // trimming, then switch to z-scores within the trimmed span.
  final span = _trimToInBed(windows);
  if (span.length < 3) return const [];

  final ws = [for (final f in span) _W(f)];
  final nWin = ws.length;

  // --- 2. Per-night z-score the discriminating features. ---
  final hrMeanList = [for (final w in ws) w.f.hrMean];
  final hrStdList = [for (final w in ws) w.f.hrStd];
  final rmssdList = [for (final w in ws) w.f.rmssd];
  final gyroStdList = [for (final w in ws) w.f.gyroStd];
  final movMeanList = [for (final w in ws) w.f.movementMean];

  final hrMeanM = _mean(hrMeanList), hrMeanS = _std(hrMeanList, hrMeanM);
  final hrStdM = _mean(hrStdList), hrStdS = _std(hrStdList, hrStdM);
  final rmssdM = _mean(rmssdList), rmssdS = _std(rmssdList, rmssdM);
  final gyroStdM = _mean(gyroStdList), gyroStdS = _std(gyroStdList, gyroStdM);
  final movMeanM = _mean(movMeanList), movMeanS = _std(movMeanList, movMeanM);

  // --- 3. Cascade per window. ---
  for (var i = 0; i < nWin; i++) {
    final w = ws[i];
    final f = w.f;

    final zHrMean = _z(f.hrMean, hrMeanM, hrMeanS);
    final zHrStd = _z(f.hrStd, hrStdM, hrStdS);
    final zRmssd = _z(f.rmssd, rmssdM, rmssdS);
    final zGyroStd = _z(f.gyroStd, gyroStdM, gyroStdS);
    final zMov = _z(f.movementMean, movMeanM, movMeanS);

    // position in [0,1): 0 = start of night, ~1 = end.
    final pos = nWin > 1 ? i / (nWin - 1) : 0.0;

    // AWAKE: restless (movement / gyro) or HR elevated.
    if (zMov > 1.0 || zGyroStd > 1.2 || zHrMean > 1.3) {
      w.stage = kAwake;
      continue;
    }

    // REM: autonomic activation = HR variability up, RMSSD down. Biased toward
    // the late half of the night by scaling the REM "evidence" with position.
    final remEvidence = (zHrStd > 0.6 && zRmssd < 0.2) ? 1.0 : 0.0;
    final remLikely = remEvidence * pos; // strong only in late night
    if (remLikely > 0.45) {
      w.stage = kRem;
      continue;
    }

    // DEEP: low, stable HR + low movement, biased toward the early half.
    final deepEvidence = (zHrMean < -0.5 && zMov < 0.0) ? 1.0 : 0.0;
    final deepLikely = deepEvidence * (1.0 - pos); // strong only early
    if (deepLikely > 0.45) {
      w.stage = kDeep;
      continue;
    }

    // Fallback: LIGHT (core) sleep.
    w.stage = kLight;
  }

  // --- 4. Smooth, merge, and emit segments. ---
  _smooth(ws);
  return _toSegments(ws);
}

/// Trim leading/trailing high-movement, high-HR windows (pre/post-bed wake).
///
/// Uses the night's own median-ish HR (mean of all) and a movement threshold
/// derived from the calmest windows so it adapts per night. Always keeps the
/// central calm block.
List<WindowFeatures> _trimToInBed(List<WindowFeatures> windows) {
  final n = windows.length;
  if (n < 5) return windows;

  final hrAll = [for (final f in windows) f.hrMean];
  final hrM = _mean(hrAll);
  final hrS = _std(hrAll, hrM);
  final movAll = [for (final f in windows) f.movementMean];
  final movM = _mean(movAll);
  final movS = _std(movAll, movM);

  bool awakeEdge(WindowFeatures f) {
    final zHr = _z(f.hrMean, hrM, hrS);
    final zMov = _z(f.movementMean, movM, movS);
    return (zMov > 0.8 && zHr > 0.5) || zHr > 1.3 || zMov > 1.5;
  }

  var lo = 0;
  while (lo < n && awakeEdge(windows[lo])) {
    lo++;
  }
  var hi = n - 1;
  while (hi > lo && awakeEdge(windows[hi])) {
    hi--;
  }

  // Safety: never trim away more than ~25% from either end.
  final maxTrim = (n * 0.25).floor();
  if (lo > maxTrim) lo = maxTrim;
  if (hi < n - 1 - maxTrim) hi = n - 1 - maxTrim;
  if (hi - lo + 1 < 3) return windows;

  return windows.sublist(lo, hi + 1);
}

/// Smooth: enforce a minimum segment length (~3 windows) by mode-filtering
/// singletons, but keep isolated AWAKE windows (brief arousals are real).
/// Then adjacent merging happens implicitly in [_toSegments].
void _smooth(List<_W> ws) {
  final n = ws.length;
  if (n < 3) return;

  // Pass 1: replace isolated singletons (different from both neighbours) with
  // the surrounding stage — except AWAKE, which we preserve.
  for (var i = 1; i < n - 1; i++) {
    final prev = ws[i - 1].stage;
    final cur = ws[i].stage;
    final next = ws[i + 1].stage;
    if (cur == kAwake) continue;
    if (cur != prev && cur != next && prev == next) {
      ws[i].stage = prev;
    }
  }

  // Pass 2: dissolve 2-window islands surrounded by a common stage (still
  // preserving AWAKE), to push segments toward the ~3-window minimum.
  for (var i = 1; i < n - 2; i++) {
    final prev = ws[i - 1].stage;
    final a = ws[i].stage;
    final b = ws[i + 1].stage;
    final next = ws[i + 2].stage;
    if (a == kAwake || b == kAwake) continue;
    if (a == b && a != prev && a != next && prev == next) {
      ws[i].stage = prev;
      ws[i + 1].stage = prev;
    }
  }
}

/// Convert per-window stages into merged [SleepSegment]s using 2-min spans.
List<SleepSegment> _toSegments(List<_W> ws) {
  final out = <SleepSegment>[];
  if (ws.isEmpty) return out;

  var runStage = ws.first.stage;
  var runStart = ws.first.f.windowStartMs;
  var runEnd = ws.first.f.windowEndMs;

  for (var i = 1; i < ws.length; i++) {
    final w = ws[i];
    if (w.stage == runStage) {
      runEnd = w.f.windowEndMs;
    } else {
      out.add(SleepSegment(runStage, runStart, runEnd));
      runStage = w.stage;
      runStart = w.f.windowStartMs;
      runEnd = w.f.windowEndMs;
    }
  }
  out.add(SleepSegment(runStage, runStart, runEnd));
  return out;
}
