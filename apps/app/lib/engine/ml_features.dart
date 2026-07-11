/// Pure-Dart port of the Python algo12 feature build, restricted to the 101
/// features the on-device model uses (see `algorithms/algo12_seq/train_ondevice.py`
/// for the whitelist) + 13 per-night z-scored features appended at the end.
///
/// Mirrors `algo5_ml/features.extract_window_features` + the `_windows` loop in
/// `algo12_seq/predict.py`:
///   - if raw samples are ~1 s apart, downsample by 2 (matches `iloc[::2]`),
///   - slide a 120 s window with a 60 s stride over [startMs, endMs),
///   - well-sampled windows compute features exactly as Python does; sparse /
///     empty windows (common on clustered device data) are IMPUTED — a tiny
///     carry-forward-HR chunk is fed through the same formulas so the model
///     labels the WHOLE in-bed span instead of only the dense minutes (which
///     previously tripped night_builder's <50%-coverage heuristic fallback).
///     Imputed rows land on the trained empty-array defaults (no train/serve
///     skew); well-sampled rows are byte-identical to Python.
///   - carry `prev` + `history` so rolling/sequence/cumulative features match,
///   - per-night HR stats (p5/p10/median/p95/mean/std) drive night-relative feats.
///
/// Excluded (not reproducible without scipy / unavailable sensors): spectral
/// bands + lf_hf, HR/RR entropy, sample-entropy, PPG, skin-temp, spo2, stress,
/// and `autonomic_balance` (its only input is lf_hf). The model was trained on
/// exactly this subset so there is no train/serve feature skew.
library;

import 'dart:math';

import '../models/sensor_record.dart';

/// Result of a feature build: feature rows (each [featureNames.length +
/// znightCols.length] long) and the 1-min-stride window start (ms) per row.
class MlFeatureRows {
  final List<List<double>> rows;
  final List<int> windowStartMs;
  const MlFeatureRows(this.rows, this.windowStartMs);
}

const int _windowSec = 120;
const int _strideSec = 60;

double _mean(List<double> xs) {
  if (xs.isEmpty) return 0.0;
  var s = 0.0;
  for (final x in xs) {
    s += x;
  }
  return s / xs.length;
}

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

double _variance(List<double> xs) {
  if (xs.length < 2) return 0.0;
  final m = _mean(xs);
  var acc = 0.0;
  for (final x in xs) {
    final d = x - m;
    acc += d * d;
  }
  return acc / xs.length;
}

/// numpy-style linear-interpolated percentile (p in 0..100).
double _percentile(List<double> sorted, double p) {
  if (sorted.isEmpty) return 0.0;
  if (sorted.length == 1) return sorted.first;
  final rank = (p / 100.0) * (sorted.length - 1);
  final lo = rank.floor();
  final hi = rank.ceil();
  if (lo == hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (rank - lo);
}

double _median(List<double> sorted) => _percentile(sorted, 50);

/// Slope of a least-squares line fit (numpy polyfit deg-1 first coeff).
double _slope(List<double> y) {
  final n = y.length;
  if (n < 2) return 0.0;
  final xMean = (n - 1) / 2.0;
  final yMean = _mean(y);
  var num = 0.0, den = 0.0;
  for (var i = 0; i < n; i++) {
    final dx = i - xMean;
    num += dx * (y[i] - yMean);
    den += dx * dx;
  }
  return den > 0 ? num / den : 0.0;
}

/// scipy.stats.skew (biased, Fisher-Pearson).
double _skew(List<double> xs) {
  final n = xs.length;
  if (n < 2) return 0.0;
  final m = _mean(xs);
  var m2 = 0.0, m3 = 0.0;
  for (final x in xs) {
    final d = x - m;
    m2 += d * d;
    m3 += d * d * d;
  }
  m2 /= n;
  m3 /= n;
  final s = pow(m2, 1.5).toDouble();
  return s > 1e-12 ? m3 / s : 0.0;
}

/// scipy.stats.kurtosis (biased, Fisher = excess).
double _kurtosis(List<double> xs) {
  final n = xs.length;
  if (n < 2) return 0.0;
  final m = _mean(xs);
  var m2 = 0.0, m4 = 0.0;
  for (final x in xs) {
    final d = x - m;
    final d2 = d * d;
    m2 += d2;
    m4 += d2 * d2;
  }
  m2 /= n;
  m4 /= n;
  return m2 > 1e-12 ? m4 / (m2 * m2) - 3.0 : 0.0;
}

/// One window's computed features as a name->value map (defaults match Python).
typedef _FMap = Map<String, double>;

class MlFeatures {
  /// Build feature rows for one night. [featureNames] is the base order (101),
  /// [znightCols] the per-night z-scored columns appended after them.
  static MlFeatureRows build(
    List<SensorRecord> recsIn,
    int startMs,
    int endMs,
    List<String> featureNames,
    List<String> znightCols,
  ) {
    if (recsIn.length < 6 || endMs <= startMs) {
      return const MlFeatureRows([], []);
    }
    // Work in seconds to mirror the Python pipeline.
    final recs = [...recsIn]..sort((a, b) => a.timestamp.compareTo(b.timestamp));

    // Downsample by 2 if samples are ~1 s apart (matches df.iloc[::2]).
    var stepped = recs;
    if (recs.length > 10) {
      final diffs = <double>[];
      for (var i = 1; i < min(200, recs.length); i++) {
        diffs.add((recs[i].timestamp - recs[i - 1].timestamp) / 1000.0);
      }
      diffs.sort();
      if (_median(diffs) < 1.5) {
        stepped = [for (var i = 0; i < recs.length; i += 2) recs[i]];
      }
    }

    final startSec = startMs ~/ 1000;
    final endSec = endMs ~/ 1000;

    // median sample interval (s) for the min-samples gate.
    final ts0 = <double>[];
    for (var i = 1; i < min(100, stepped.length); i++) {
      ts0.add((stepped[i].timestamp - stepped[i - 1].timestamp) / 1000.0);
    }
    ts0.sort();
    final mi = ts0.isEmpty ? 1.0 : _median(ts0);
    final minSamples = max(3, (_windowSec / mi * 0.25).toInt());

    // Night-level HR stats (over the full in-bed span).
    final nightHr = <double>[];
    for (final r in stepped) {
      if (r.heartRate > 30 && r.heartRate < 200) {
        nightHr.add(r.heartRate.toDouble());
      }
    }
    _NightStats? ns;
    if (nightHr.length >= 10) {
      final sorted = [...nightHr]..sort();
      ns = _NightStats(
        p5: _percentile(sorted, 5),
        p10: _percentile(sorted, 10),
        median: _percentile(sorted, 50),
        p95: _percentile(sorted, 95),
        meanN: _mean(nightHr),
        stdN: nightHr.length > 10 ? _std(nightHr) : 1.0,
      );
    }

    final rhr = _computeRhr(stepped);

    // Index records by second for window slicing.
    final fmaps = <_FMap>[];
    final starts = <int>[];
    final history = <_FMap>[];
    _FMap? prev;

    // Carried-forward HR for imputing sparse windows. Seeded from the night
    // median (a sensible sleeping-HR prior) so the very first windows — before
    // any well-sampled window has set `prev` — still get a realistic level
    // instead of a flat default. Updated to the last well-sampled hr_mean.
    var carryHr = ns?.median ?? (nightHr.isNotEmpty ? _median([...nightHr]..sort()) : 60.0);

    var ws = startSec;
    while (ws + _windowSec <= endSec) {
      final we = ws + _windowSec;
      final chunk = <SensorRecord>[];
      for (final r in stepped) {
        final t = r.timestamp ~/ 1000;
        if (t >= ws && t < we) chunk.add(r);
        if (t >= we) break;
      }
      // Count valid HR samples — a window is "well sampled" only if it has
      // enough HR (>= 3, matching _windowFeatures' internal floor) AND clears
      // the night's median-interval sample gate. Sparse/clustered device data
      // leaves most windows below this; we still emit them, imputed, so the
      // model labels the WHOLE span (no <50% coverage heuristic fallback).
      var hrCount = 0;
      for (final r in chunk) {
        if (r.heartRate > 30) hrCount++;
      }
      final wellSampled = chunk.length >= minSamples && hrCount >= 3;
      _FMap? f;
      if (wellSampled) {
        f = _windowFeatures(chunk, rhr, startSec, endSec, prev, history, ns);
      }
      if (f == null) {
        // Impute: synthesize a tiny chunk at the window midpoint carrying the
        // last known HR forward, zero movement/RR. _windowFeatures then runs
        // its normal code paths (HRV-unavailable defaults, movement=0) so the
        // imputed row uses EXACTLY the trained defaults — no train/serve skew.
        // Temporal / sequence / rolling / cumulative features stay correct
        // because they derive from the timestamp + prev + history, not samples.
        final mid = (ws + we) ~/ 2;
        final synth = _syntheticChunk(mid, carryHr);
        f = _windowFeatures(synth, rhr, startSec, endSec, prev, history, ns);
      } else {
        carryHr = f['hr_mean'] ?? carryHr;
      }
      if (f == null) {
        // Should not happen (synthetic chunk always has >=3 HR samples), but
        // stay defensive: skip rather than crash.
        ws += _strideSec;
        continue;
      }
      fmaps.add(f);
      starts.add(ws * 1000);
      prev = f;
      history.add(f);
      ws += _strideSec;
    }

    if (fmaps.length < 3) return const MlFeatureRows([], []);

    // Assemble base feature matrix in the model's order.
    final base = [
      for (final f in fmaps)
        [for (final name in featureNames) f[name] ?? 0.0],
    ];

    // Append per-night z-scored columns (computed within this night).
    final znCols = <List<double>>[];
    for (final c in znightCols) {
      final col = [for (final f in fmaps) f[c] ?? 0.0];
      final mu = _mean(col);
      final sd = _std(col) + 1e-6;
      znCols.add([for (final v in col) (v - mu) / sd]);
    }

    final rows = <List<double>>[];
    for (var i = 0; i < fmaps.length; i++) {
      final row = [...base[i]];
      for (final zc in znCols) {
        row.add(zc[i]);
      }
      // nan/inf -> 0 (matches np.nan_to_num).
      for (var k = 0; k < row.length; k++) {
        if (row[k].isNaN || row[k].isInfinite) row[k] = 0.0;
      }
      rows.add(row);
    }
    return MlFeatureRows(rows, starts);
  }

  /// Resting HR = lowest 5-min mean HR over per-second samples (compute_rhr).
  static double _computeRhr(List<SensorRecord> recs) {
    final hrs = [for (final r in recs) r.heartRate.toDouble()];
    final valid = [for (final h in hrs) if (h > 0) h];
    const windowSec = 300;
    if (valid.length < windowSec) {
      if (valid.isEmpty) return 60.0;
      final s = [...valid]..sort();
      return _median(s);
    }
    var best = 999.0;
    const step = 30;
    for (var i = 0; i + windowSec < hrs.length; i += step) {
      final chunkValid = <double>[];
      for (var k = i; k < i + windowSec; k++) {
        if (hrs[k] > 0) chunkValid.add(hrs[k]);
      }
      if (chunkValid.length >= windowSec * 0.5) {
        final avg = _mean(chunkValid);
        if (avg < best) best = avg;
      }
    }
    return best < 999 ? best : 60.0;
  }

  /// Build a 3-sample synthetic chunk for an empty/sparse window: all samples
  /// at the carried-forward HR, placed around the window midpoint, with zero
  /// movement / accel / gyro and no RR. Fed to [_windowFeatures] so an imputed
  /// window goes through the identical formulas and lands on the trained
  /// defaults (HRV unavailable, movement 0, HR continuity from carry-forward).
  ///
  /// 3 samples is the minimum [_windowFeatures] requires (`hrV.length >= 3`);
  /// using a constant HR keeps hr_std / hr_range / hr_cv at 0 — the same values
  /// a flat-HR window of any length would produce — so size has no skew effect.
  static List<SensorRecord> _syntheticChunk(int midSec, double hr) {
    final hrInt = hr.round();
    final mid = midSec * 1000;
    return [
      for (var k = -1; k <= 1; k++)
        SensorRecord(
          timestamp: mid + k * 1000,
          heartRate: hrInt,
          rr1Ms: 0,
          rr2Ms: 0,
          rr3Ms: 0,
          accelX: 0,
          accelY: 0,
          accelZ: 0,
          gyro: 0,
          spo2: 0,
        ),
    ];
  }

  /// Port of extract_window_features for the portable feature subset.
  static _FMap? _windowFeatures(
    List<SensorRecord> chunk,
    double rhr,
    int startSec,
    int endSec,
    _FMap? prev,
    List<_FMap> history,
    _NightStats? ns,
  ) {
    final hrAll = [for (final r in chunk) r.heartRate.toDouble()];
    final hrV = [for (final h in hrAll) if (h > 30) h];
    if (hrV.length < 3) return null;

    final mv = [for (final r in chunk) r.movement];
    final rr = <double>[];
    for (final r in chunk) {
      final v = r.rr1Ms.toDouble();
      if (v > 200 && v < 2500) rr.add(v);
    }

    final hrSorted = [...hrV]..sort();
    final hrMean = _mean(hrV);
    final hrMedian = _median(hrSorted);
    final hrStd = hrV.length > 1 ? _std(hrV) : 0.0;
    final hrIqr = hrV.length > 4
        ? _percentile(hrSorted, 75) - _percentile(hrSorted, 25)
        : hrStd;
    final hrMin = hrSorted.first;
    final hrMax = hrSorted.last;
    final hrP10 = hrV.length > 4 ? _percentile(hrSorted, 10) : hrMin;
    final hrP90 = hrV.length > 4 ? _percentile(hrSorted, 90) : hrMax;
    final hrAboveRhr = hrMean - rhr;
    final hrRange = hrMax - hrMin;

    double hrVsNightPct = 0.5, hrBelowNightP10 = 0.0, hrVsNightMedian = 0.0;
    double hrZ = 0.0;
    if (ns != null) {
      final nightRange = max(ns.p95 - ns.p5, 1.0);
      hrVsNightPct = (hrMean - ns.p5) / nightRange;
      var below = 0;
      for (final h in hrV) {
        if (h < ns.p10) below++;
      }
      hrBelowNightP10 = hrV.isNotEmpty ? below / hrV.length : 0.5;
      hrVsNightMedian = hrMean - ns.median;
      final stdN = max(ns.stdN, 0.5);
      hrZ = (hrMean - ns.meanN) / stdN;
    }

    final hrTrend = hrV.length > 10 ? _slope(hrV) * hrV.length : 0.0;

    var hrMasd = 0.0, hrSkew = 0.0, hrKurt = 0.0, hrAccel = 0.0, hrCv = 0.0;
    if (hrV.length > 5) {
      final diffs = <double>[];
      for (var i = 1; i < hrV.length; i++) {
        diffs.add((hrV[i] - hrV[i - 1]).abs());
      }
      hrMasd = _mean(diffs);
      hrSkew = _skew(hrV);
      hrKurt = _kurtosis(hrV);
      if (hrV.length > 10) {
        final d2 = <double>[];
        for (var i = 2; i < hrV.length; i++) {
          d2.add((hrV[i] - 2 * hrV[i - 1] + hrV[i - 2]).abs());
        }
        hrAccel = _mean(d2);
      }
      hrCv = hrMean > 0 ? hrStd / hrMean : 0.0;
    }

    final hrRangeNorm = rhr > 30 ? hrRange / rhr : 0.0;
    var hrStability = hrCv > 0 ? 1.0 / max(hrCv, 0.01) : 100.0;
    if (hrStability > 100.0) hrStability = 100.0;
    final hrRangeBelow5 = hrRange < 5.0 ? 1.0 : 0.0;
    final deepCv = max(0.0, 1.0 - hrCv * 10);
    final deepHr = max(0.0, 1.0 - hrAboveRhr / 15.0);
    final deepLikelihood = deepCv * deepHr;
    double stabilityVsNight = 0.0;
    if (ns != null) {
      final nightHrRange = max(ns.p95 - ns.p5, 1.0);
      stabilityVsNight = (1.0 - hrRange / nightHrRange).clamp(-1.0, 1.0);
    }

    // HRV / RR
    var rmssd = 0.0,
        sdnn = 0.0,
        pnn50 = 0.0,
        pnn20 = 0.0,
        rrMean = 0.0,
        rrStd = 0.0,
        rrTrend = 0.0,
        hrvAvailable = 0.0,
        rrCv = 0.0;
    var sd1 = 0.0, sd2 = 0.0, sd1Sd2 = 0.0;
    if (rr.length > 3) {
      hrvAvailable = 1.0;
      final diffs = <double>[];
      for (var i = 1; i < rr.length; i++) {
        diffs.add(rr[i] - rr[i - 1]);
      }
      final clean = [for (final d in diffs) if (d.abs() < 300) d];
      if (clean.length > 2) {
        var sq = 0.0;
        var n50 = 0, n20 = 0;
        for (final d in clean) {
          sq += d * d;
          if (d.abs() > 50) n50++;
          if (d.abs() > 20) n20++;
        }
        rmssd = sqrt(sq / clean.length);
        pnn50 = n50 / clean.length * 100;
        pnn20 = n20 / clean.length * 100;
      }
      rrMean = _mean(rr);
      rrStd = _std(rr);
      sdnn = rrStd;
      if (rr.length > 10) rrTrend = _slope(rr) * rr.length;
      rrCv = rrMean > 0 ? rrStd / rrMean : 0.0;
    }
    if (rr.length > 5) {
      final diffs = <double>[];
      for (var i = 1; i < rr.length; i++) {
        diffs.add(rr[i] - rr[i - 1]);
      }
      sd1 = _std(diffs) / sqrt2;
      final sd2sq = 2 * _variance(rr) - sd1 * sd1;
      sd2 = sqrt(max(sd2sq, 0.0001));
      sd1Sd2 = sd2 > 0.01 ? sd1 / sd2 : 1.0;
    }

    // Movement
    final mvSorted = [...mv]..sort();
    final mvMean = _mean(mv);
    final mvStd = mv.length > 1 ? _std(mv) : 0.0;
    final mvMax = mvSorted.isEmpty ? 0.0 : mvSorted.last;
    final mvP90 = mv.length > 4 ? _percentile(mvSorted, 90) : mvMax;
    final mvP95 = mv.length > 4 ? _percentile(mvSorted, 95) : mvMax;
    var mvEnergy = 0.0;
    for (final m in mv) {
      mvEnergy += m * m;
    }
    double mvZcr = 0.0;
    if (mv.length > 2) {
      var crossings = 0;
      for (var i = 1; i < mv.length; i++) {
        final a = mv[i - 1] > 0.1 ? 1 : 0;
        final b = mv[i] > 0.1 ? 1 : 0;
        if (a != b) crossings++;
      }
      mvZcr = crossings / mv.length;
    }
    double mvActiveFrac = 0.0;
    if (mv.isNotEmpty) {
      var c = 0;
      for (final m in mv) {
        if (m > 0.05) c++;
      }
      mvActiveFrac = c / mv.length;
    }
    var mvBurst = 0;
    if (mv.length > 2) {
      for (var i = 1; i < mv.length; i++) {
        final a = mv[i - 1] > 0.08 ? 1 : 0;
        final b = mv[i] > 0.08 ? 1 : 0;
        if (b - a == 1) mvBurst++;
      }
    }

    final accX = [for (final r in chunk) r.accelX];
    final accY = [for (final r in chunk) r.accelY];
    final accZ = [for (final r in chunk) r.accelZ];
    final accXStd = _std(accX);
    final accYStd = _std(accY);
    final accMag = <double>[];
    for (var i = 0; i < chunk.length; i++) {
      accMag.add(sqrt(accX[i] * accX[i] + accY[i] * accY[i] + accZ[i] * accZ[i]));
    }
    final accMagStd = _std(accMag);
    final accZVar = accZ.length > 2 ? _variance(accZ) : 0.0;

    final gyroAbs = [for (final r in chunk) r.gyro.abs()];
    final gyroMean = _mean(gyroAbs);
    final gyroVals = [for (final r in chunk) r.gyro];
    final gyroStd = _std(gyroVals);
    final gyroMax = gyroVals.isEmpty
        ? 0.0
        : gyroVals.reduce((a, b) => a > b ? a : b);

    // Temporal
    final midTs = chunk[chunk.length ~/ 2].timestamp / 1000.0;
    var hoursSinceOnset = 0.0;
    var fractionOfNight = 0.5;
    if (endSec > startSec) {
      hoursSinceOnset = (midTs - startSec) / 3600.0;
      fractionOfNight = ((midTs - startSec) / (endSec - startSec)).clamp(0.0, 1.0);
    }
    final minsSince = (midTs - startSec) / 60.0;
    final ultradianSin = sin(2 * pi * minsSince / 90);
    final ultradianCos = cos(2 * pi * minsSince / 90);

    // Cross (autonomic_balance excluded; lf_hf not ported)
    final hrMvInteraction = hrAboveRhr * mvMean;
    final hrvHrRatio = hrMean > 0 ? rmssd / hrMean : 0.0;

    // HR local baseline deviation
    var hrAboveLocalP25 = hrAboveRhr;
    if (history.length >= 3) {
      final recent = <double>[];
      for (final h in history.sublist(max(0, history.length - 10))) {
        recent.add(h['hr_mean'] ?? hrMean);
      }
      recent.sort();
      hrAboveLocalP25 = hrMean - _percentile(recent, 25);
    }

    // Deltas
    var deltaHr = 0.0, deltaMv = 0.0, deltaHrv = 0.0;
    if (prev != null) {
      deltaHr = hrMean - (prev['hr_mean'] ?? hrMean);
      deltaMv = mvMean - (prev['mv_mean'] ?? mvMean);
      deltaHrv = rmssd - (prev['rmssd'] ?? rmssd);
    }

    // 3-window rolling
    var rollHrMean = hrMean,
        rollHrStd = 0.0,
        rollMvMean = mvMean,
        rollMvStd = 0.0,
        rollHrvMean = rmssd;
    if (history.length >= 2) {
      final h2 = history.sublist(history.length - 2);
      final rHr = [for (final h in h2) h['hr_mean'] ?? hrMean, hrMean];
      final rMv = [for (final h in h2) h['mv_mean'] ?? mvMean, mvMean];
      final rHrv = [for (final h in h2) h['rmssd'] ?? rmssd, rmssd];
      rollHrMean = _mean(rHr);
      rollHrStd = _std(rHr);
      rollMvMean = _mean(rMv);
      rollMvStd = _std(rMv);
      rollHrvMean = _mean(rHrv);
    }

    // 10-window rolling
    var roll10HrMean = hrMean, roll10HrStd = 0.0, roll10MvMean = mvMean;
    if (history.length >= 9) {
      final h9 = history.sublist(history.length - 9);
      final rHr = [for (final h in h9) h['hr_mean'] ?? hrMean, hrMean];
      final rMv = [for (final h in h9) h['mv_mean'] ?? mvMean, mvMean];
      roll10HrMean = _mean(rHr);
      roll10HrStd = _std(rHr);
      roll10MvMean = _mean(rMv);
    }
    final hrDevFromRoll = hrMean - rollHrMean;
    final hrDevFromRoll10 = hrMean - roll10HrMean;

    // 30-min rolling
    var roll30HrTrend = 0.0, roll30HrvStd = 0.0, roll30HrRange = 0.0;
    if (history.length >= 15) {
      final h15 = history.sublist(history.length - 15);
      final hrM = [for (final h in h15) h['hr_mean'] ?? 0.0];
      final hrvM = [for (final h in h15) h['rmssd'] ?? 0.0];
      roll30HrTrend = hrM.length > 2 ? _slope(hrM) : 0.0;
      roll30HrvStd = _std(hrvM);
      roll30HrRange =
          hrM.reduce((a, b) => a > b ? a : b) - hrM.reduce((a, b) => a < b ? a : b);
    }

    // 90-min rolling / sleep cycle
    var roll90HrStd = 0.0, roll90HrvTrend = 0.0, hrCyclePos = 0.0;
    if (history.length >= 45) {
      final h45 = history.sublist(history.length - 45);
      final hrM = [for (final h in h45) h['hr_mean'] ?? 0.0];
      final hrvM = [for (final h in h45) h['rmssd'] ?? 0.0];
      roll90HrStd = _std(hrM);
      roll90HrvTrend = hrvM.length > 2 ? _slope(hrvM) : 0.0;
      final first = hrM.sublist(0, 22);
      final second = hrM.sublist(22);
      hrCyclePos = _mean(second) - _mean(first);
    }

    // Sequence context
    final prev1Hr = prev?['hr_mean'] ?? hrMean;
    final prev1Mv = prev?['mv_mean'] ?? mvMean;
    final prev1Hrv = prev?['rmssd'] ?? rmssd;
    var prev2Hr = hrMean, prev2Mv = mvMean, prev3Hr = hrMean;
    if (history.length >= 2) {
      prev2Hr = history[history.length - 2]['hr_mean'] ?? hrMean;
      prev2Mv = history[history.length - 2]['mv_mean'] ?? mvMean;
    }
    if (history.length >= 3) {
      prev3Hr = history[history.length - 3]['hr_mean'] ?? hrMean;
    }
    final prev1HrDelta = prev1Hr - prev2Hr;
    var hrTrend5 = 0.0, mvTrend5 = 0.0;
    if (history.length >= 4) {
      final h4 = history.sublist(history.length - 4);
      final hr5 = [for (final h in h4) h['hr_mean'] ?? hrMean, hrMean];
      final mv5 = [for (final h in h4) h['mv_mean'] ?? mvMean, mvMean];
      hrTrend5 = _slope(hr5);
      mvTrend5 = _slope(mv5);
    }

    // Sleep architecture
    var expectedCyclePhase = 0.5, sleepCycleNumber = 0.0;
    final minsSinceOnset = (midTs - startSec) / 60.0;
    expectedCyclePhase = (minsSinceOnset % 90) / 90.0;
    sleepCycleNumber = (minsSinceOnset / 90).floorToDouble();
    final cumulativeSleepHrs = history.length * (_windowSec / 3600.0);
    var cumDeep = 0.0, cumRem = 0.0, cumAwake = 0.0;
    if (history.isNotEmpty) {
      final nH = history.length;
      var deepC = 0, remC = 0, awakeC = 0;
      for (final h in history) {
        final ar = h['hr_above_rhr'] ?? 10;
        final mm = h['mv_mean'] ?? 1;
        final iqr = h['hr_iqr'] ?? 0;
        if (ar < 5 && mm < 0.3) deepC++;
        if (iqr > 8 && mm < 0.5) remC++;
        if (mm > 0.3 || ar > 15) awakeC++;
      }
      cumDeep = deepC / nH;
      cumRem = remC / nH;
      cumAwake = awakeC / nH;
    }

    return {
      'hr_mean': hrMean,
      'hr_median': hrMedian,
      'hr_std': hrStd,
      'hr_iqr': hrIqr,
      'hr_min': hrMin,
      'hr_max': hrMax,
      'hr_p10': hrP10,
      'hr_p90': hrP90,
      'hr_above_rhr': hrAboveRhr,
      'hr_trend': hrTrend,
      'hr_range': hrRange,
      'hr_masd': hrMasd,
      'hr_skewness': hrSkew,
      'hr_kurtosis': hrKurt,
      'hr_accel': hrAccel,
      'hr_cv': hrCv,
      'hr_range_norm': hrRangeNorm,
      'rmssd': rmssd,
      'sdnn': sdnn,
      'pnn50': pnn50,
      'pnn20': pnn20,
      'rr_mean': rrMean,
      'rr_std': rrStd,
      'rr_trend': rrTrend,
      'hrv_available': hrvAvailable,
      'rr_cv': rrCv,
      'sd1': sd1,
      'sd2': sd2,
      'sd1_sd2_ratio': sd1Sd2,
      'mv_mean': mvMean,
      'mv_std': mvStd,
      'mv_max': mvMax,
      'mv_p90': mvP90,
      'mv_p95': mvP95,
      'mv_energy': mvEnergy,
      'mv_zcr': mvZcr,
      'mv_active_frac': mvActiveFrac,
      'mv_burst_count': mvBurst.toDouble(),
      'acc_x_std': accXStd,
      'acc_y_std': accYStd,
      'acc_mag_std': accMagStd,
      'gyro_mean': gyroMean,
      'gyro_std': gyroStd,
      'hours_since_onset': hoursSinceOnset,
      'fraction_of_night': fractionOfNight,
      'ultradian_sin': ultradianSin,
      'ultradian_cos': ultradianCos,
      'hr_mv_interaction': hrMvInteraction,
      'hrv_hr_ratio': hrvHrRatio,
      'delta_hr': deltaHr,
      'delta_mv': deltaMv,
      'delta_hrv': deltaHrv,
      'prev1_hr': prev1Hr,
      'prev1_mv': prev1Mv,
      'prev1_hrv': prev1Hrv,
      'prev2_hr': prev2Hr,
      'prev2_mv': prev2Mv,
      'prev3_hr': prev3Hr,
      'prev1_hr_delta': prev1HrDelta,
      'hr_trend_5win': hrTrend5,
      'mv_trend_5win': mvTrend5,
      'roll_hr_mean': rollHrMean,
      'roll_hr_std': rollHrStd,
      'roll_mv_mean': rollMvMean,
      'roll_mv_std': rollMvStd,
      'roll_hrv_mean': rollHrvMean,
      'roll10_hr_mean': roll10HrMean,
      'roll10_hr_std': roll10HrStd,
      'roll10_mv_mean': roll10MvMean,
      'hr_dev_from_roll': hrDevFromRoll,
      'hr_dev_from_roll10': hrDevFromRoll10,
      'expected_cycle_phase': expectedCyclePhase,
      'sleep_cycle_number': sleepCycleNumber,
      'cumulative_sleep_hrs': cumulativeSleepHrs,
      'cumulative_deep_proxy': cumDeep,
      'cumulative_rem_proxy': cumRem,
      'cumulative_awake_proxy': cumAwake,
      'hr_vs_night_pct': hrVsNightPct,
      'hr_below_night_p10': hrBelowNightP10,
      'hr_vs_night_median': hrVsNightMedian,
      'hr_stability': hrStability,
      'hr_range_below_5': hrRangeBelow5,
      'deep_likelihood': deepLikelihood,
      'stability_vs_night': stabilityVsNight,
      'hr_above_local_p25': hrAboveLocalP25,
      'roll30_hr_trend': roll30HrTrend,
      'roll30_hrv_std': roll30HrvStd,
      'roll30_hr_range': roll30HrRange,
      'roll90_hr_std': roll90HrStd,
      'roll90_hrv_trend': roll90HrvTrend,
      'hr_cycle_position': hrCyclePos,
      'hr_z': hrZ,
      'acc_z_var': accZVar,
      'gyro_max': gyroMax,
      'hr_rise_after_burst': _hrRiseAfterBurst(chunk),
      'atonia_score': _std(hrV) / (mvMean + 0.05),
      'breath_irreg': _breathIrreg(rr),
      'hr_accel_var': _hrAccelVar(hrV),
      'hr_masd_std': _hrMasdStd(hrV),
      'hr_var_x_level': hrV.length > 3 ? _std(hrV) * _mean(hrV) : 0.0,
    };
  }

  // --- NEW features from build_aug.new_features (gyro/HR coupling etc.) ---
  static double _hrRiseAfterBurst(List<SensorRecord> chunk) {
    final gy = [for (final r in chunk) r.gyro];
    final hr = [for (final r in chunk) r.heartRate.toDouble()];
    if (gy.length <= 10 || hr.length != gy.length) return 0.0;
    final thr = _mean(gy) + 2 * _std(gy);
    final rises = <double>[];
    for (var i = 0; i < gy.length; i++) {
      if (gy[i] > thr) {
        final b = min(hr.length, i + 15);
        final seg = [for (var k = i; k < b; k++) if (hr[k] > 30) hr[k]];
        if (seg.length > 2) {
          rises.add(seg.reduce(max) - seg.reduce(min));
        }
      }
    }
    return rises.isEmpty ? 0.0 : _mean(rises);
  }

  static double _breathIrreg(List<double> rrIn) {
    final rr = [for (final v in rrIn) if (v > 300 && v < 2000) v];
    if (rr.length <= 4) return 0.0;
    final d = <double>[];
    for (var i = 1; i < rr.length; i++) {
      d.add(rr[i] - rr[i - 1]);
    }
    return _std(d);
  }

  static double _hrAccelVar(List<double> hrV) {
    if (hrV.length <= 3) return 0.0;
    final d2 = <double>[];
    for (var i = 2; i < hrV.length; i++) {
      d2.add(hrV[i] - 2 * hrV[i - 1] + hrV[i - 2]);
    }
    return d2.isEmpty ? 0.0 : _variance(d2);
  }

  static double _hrMasdStd(List<double> hrV) {
    if (hrV.length <= 3) return 0.0;
    final d1 = <double>[];
    for (var i = 1; i < hrV.length; i++) {
      d1.add((hrV[i] - hrV[i - 1]).abs());
    }
    return _std(d1);
  }
}

class _NightStats {
  final double p5, p10, median, p95, meanN, stdN;
  const _NightStats({
    required this.p5,
    required this.p10,
    required this.median,
    required this.p95,
    required this.meanN,
    required this.stdN,
  });
}
