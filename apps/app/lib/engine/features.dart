/// On-device feature extraction (pure Dart, no deps beyond dart:math).
///
/// Buckets raw [SensorRecord]s into fixed 2-minute windows and computes
/// per-window aggregate features (HR stats, HRV from RR intervals, movement,
/// gyro, SpO2). These windows feed both [stageNight] (sleep staging) and the
/// nightly vitals aggregation in [NightBuilder].
///
/// All math is NaN/div-by-zero safe: empty/degenerate inputs yield 0.0.
library;

import 'dart:math';

import '../models/sensor_record.dart';

/// Fixed analysis window length in milliseconds (2 minutes).
const int kWindowMs = 120000;

/// Aggregate features for one 2-minute window.
class WindowFeatures {
  /// Epoch-ms aligned start of this window (multiple of [kWindowMs]).
  final int windowStartMs;

  // Heart-rate stats (bpm).
  final double hrMean;
  final double hrStd;
  final double hrMin;
  final double hrMax;
  final double hrRange;

  // HRV from RR intervals (ms).
  final double rmssd; // root-mean-square of successive RR diffs
  final double sdnn; // std-dev of RR intervals

  // Motion.
  final double gyroMean;
  final double gyroStd;
  final double movementMean;
  final double movementStd;

  // Blood oxygen (raw, may be unreliable).
  final double spo2Mean;

  /// Number of raw records that fell into this window.
  final int n;

  const WindowFeatures({
    required this.windowStartMs,
    required this.hrMean,
    required this.hrStd,
    required this.hrMin,
    required this.hrMax,
    required this.hrRange,
    required this.rmssd,
    required this.sdnn,
    required this.gyroMean,
    required this.gyroStd,
    required this.movementMean,
    required this.movementStd,
    required this.spo2Mean,
    required this.n,
  });

  /// End of this window in epoch ms.
  int get windowEndMs => windowStartMs + kWindowMs;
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

/// Population standard deviation, 0.0 if fewer than 2 points.
double _std(List<double> xs) {
  if (xs.length < 2) return 0.0;
  final m = _mean(xs);
  var acc = 0.0;
  for (final x in xs) {
    final d = x - m;
    acc += d * d;
  }
  final v = acc / xs.length;
  return v > 0 ? sqrt(v) : 0.0;
}

/// Bucket [recs] into fixed 2-minute windows and compute [WindowFeatures].
///
/// Windows are aligned to absolute epoch-ms boundaries (floor to [kWindowMs]),
/// so the same wall-clock interval always maps to the same window regardless of
/// where the record stream starts. Empty windows are skipped. Records are
/// grouped by their [SensorRecord.timestamp] (epoch ms).
List<WindowFeatures> extractWindows(List<SensorRecord> recs) {
  if (recs.isEmpty) return const [];

  // Group records by aligned window start.
  final Map<int, List<SensorRecord>> buckets = {};
  for (final r in recs) {
    if (r.timestamp <= 0) continue;
    final start = (r.timestamp ~/ kWindowMs) * kWindowMs;
    (buckets[start] ??= <SensorRecord>[]).add(r);
  }
  if (buckets.isEmpty) return const [];

  final starts = buckets.keys.toList()..sort();
  final out = <WindowFeatures>[];

  for (final start in starts) {
    final group = buckets[start]!;

    final hr = <double>[];
    final gyro = <double>[];
    final mov = <double>[];
    final spo2 = <double>[];
    final rr = <double>[]; // all valid RR intervals (ms), in record order

    for (final r in group) {
      if (r.heartRate > 0) hr.add(r.heartRate.toDouble());
      gyro.add(r.gyro);
      mov.add(r.movement);
      if (r.spo2 > 0) spo2.add(r.spo2.toDouble());
      // Gather RR intervals in stream order (rr1, rr2, rr3) when present.
      if (r.rr1Ms > 0) rr.add(r.rr1Ms.toDouble());
      if (r.rr2Ms > 0) rr.add(r.rr2Ms.toDouble());
      if (r.rr3Ms > 0) rr.add(r.rr3Ms.toDouble());
    }

    final hrMean = _mean(hr);
    final hrStd = _std(hr);
    final hrMin = hr.isEmpty ? 0.0 : hr.reduce(min);
    final hrMax = hr.isEmpty ? 0.0 : hr.reduce(max);

    // RMSSD: root-mean-square of successive RR differences.
    var rmssd = 0.0;
    if (rr.length >= 2) {
      var acc = 0.0;
      var cnt = 0;
      for (var i = 1; i < rr.length; i++) {
        final d = rr[i] - rr[i - 1];
        acc += d * d;
        cnt++;
      }
      rmssd = cnt > 0 ? sqrt(acc / cnt) : 0.0;
    }

    // SDNN: std-dev of RR intervals.
    final sdnn = _std(rr);

    out.add(WindowFeatures(
      windowStartMs: start,
      hrMean: hrMean,
      hrStd: hrStd,
      hrMin: hrMin,
      hrMax: hrMax,
      hrRange: hrMax - hrMin,
      rmssd: rmssd,
      sdnn: sdnn,
      gyroMean: _mean(gyro),
      gyroStd: _std(gyro),
      movementMean: _mean(mov),
      movementStd: _std(mov),
      spo2Mean: _mean(spo2),
      n: group.length,
    ));
  }

  return out;
}
