/// Reverse-engineered Bevel scoring formulas, ported EXACTLY from the Python
/// reference implementation. Pure Dart, dart:math only.
///
/// Covers: recovery score, sleep score, stress score (+band), and the energy
/// bank simulation. These constants are the RE'd Bevel values — do not "tune"
/// them here; they are meant to match the Python source 1:1.
library;

import 'dart:math';

// ---------------------------------------------------------------------------
// RECOVERY
// ---------------------------------------------------------------------------

/// One recovery component subscore in [0, 100].
///
/// Measures how far `today` deviates from `baseline` in units of `scale`.
/// When [inverted] is true (e.g. RHR, where lower-than-baseline is good),
/// the deviation direction is flipped. A deviation of -1.0 or worse -> 0,
/// 0 -> 50, +1.0 or better -> 100.
double componentSubscore(
  double today,
  double baseline,
  double scale, {
  bool inverted = false,
}) {
  double dev;
  if (scale == 0) {
    dev = 0.0;
  } else {
    dev = inverted ? (baseline - today) / scale : (today - baseline) / scale;
  }
  if (dev < -1.0) return 0.0;
  final devCap = min(dev, 1.0);
  return (devCap * 0.5 + 0.5) * 100.0;
}

/// Recovery score in [1, 100].
///
/// Weighted blend of HRV (higher is better), RHR (lower is better) and sleep
/// score, plus a sleep-quality nudge term `(sub_sleep - 50) * 0.20`.
double recoveryScore(
  double hrv,
  double hrvBaseline,
  double rhr,
  double rhrBaseline,
  double sleepScoreValue, {
  double wHrv = 0.40,
  double wRhr = 0.30,
  double wSleep = 0.30,
  double hrvScale = 50.0,
  double rhrScale = 50.0,
}) {
  final subHrv = componentSubscore(hrv, hrvBaseline, hrvScale, inverted: false);
  final subRhr = componentSubscore(rhr, rhrBaseline, rhrScale, inverted: true);
  final subSleep = max(0.0, min(100.0, sleepScoreValue));
  final score = wHrv * subHrv +
      wRhr * subRhr +
      wSleep * subSleep +
      (subSleep - 50.0) * 0.20;
  return max(1.0, min(100.0, score));
}

// ---------------------------------------------------------------------------
// SLEEP SCORE
// ---------------------------------------------------------------------------

/// Component weights for the sleep score, in component order:
/// [asleep_ratio, hr_dip, rem_ratio, deep_ratio, efficiency, continuity].
const List<double> kSleepWeights = [0.35, 0.20, 0.20, 0.10, 0.075, 0.075];

/// Component exponents (sharpness of the reward curve), same order as weights.
const List<double> kSleepExponents = [3.0, 2.0, 2.0, 3.0, 15.0, 10.0];

/// Age-dependent targets: returns (T_dip, T_rem, T_deep).
///
/// REM target is constant 0.20 across ages; dip and deep shrink slightly with
/// age. A null age yields the population default.
({double dip, double rem, double deep}) targetTriple(int? age) {
  if (age == null) return (dip: 0.125, rem: 0.20, deep: 0.255);
  if (age < 30) return (dip: 0.15, rem: 0.20, deep: 0.30);
  if (age < 40) return (dip: 0.14, rem: 0.20, deep: 0.29);
  if (age < 50) return (dip: 0.13, rem: 0.20, deep: 0.28);
  return (dip: 0.12, rem: 0.20, deep: 0.27);
}

/// Sleep score in [0, 100], or null if no component had data.
///
/// For each non-null component: r = ratio/target; s = min(1, r^exp);
/// accumulate weight*s and weight. Final = acc * 100 / wsum (clamped 0..100).
///
/// `asleepRatio` target is 1.0, `efficiency` target 0.97, `continuity` target
/// 1.0; `hrDip`, `remRatio`, `deepRatio` use the age-dependent triple.
double? sleepScore({
  double? asleepRatio,
  double? hrDip,
  double? remRatio,
  double? deepRatio,
  double? efficiency,
  double? continuity,
  int? age,
}) {
  final t = targetTriple(age);
  // Component values paired with their targets, in weight/exponent order.
  final values = <double?>[
    asleepRatio,
    hrDip,
    remRatio,
    deepRatio,
    efficiency,
    continuity,
  ];
  final targets = <double>[1.0, t.dip, t.rem, t.deep, 0.97, 1.0];

  var acc = 0.0;
  var wsum = 0.0;
  for (var i = 0; i < values.length; i++) {
    final v = values[i];
    if (v == null) continue;
    final target = targets[i];
    if (target <= 0) continue;
    final r = v / target;
    final s = min(1.0, pow(r, kSleepExponents[i]).toDouble());
    acc += kSleepWeights[i] * s;
    wsum += kSleepWeights[i];
  }
  if (wsum == 0) return null;
  final score = acc * 100.0 / wsum;
  return max(0.0, min(100.0, score));
}

// ---------------------------------------------------------------------------
// STRESS
// ---------------------------------------------------------------------------

const double kStressWHr = 0.4;
const double kStressWHrv = 0.6;
const double kStressLowCutoff = 34.0;
const double kStressHighCutoff = 67.0;

/// Piecewise-linear HRV percentile -> stress-contribution curve.
/// Each entry is (percentile, value); interpolated between knots.
const List<List<double>> kHrvCurve = [
  [0.0, 0.0],
  [0.10, 3.0],
  [0.40, 18.0],
  [0.50, 30.0],
  [0.75, 45.0],
  [0.90, 60.0],
  [0.97, 85.0],
  [1.0, 100.0],
];

double _clamp(double v, double lo, double hi) => v < lo ? lo : (v > hi ? hi : v);

/// Linear interpolation over a sorted list of (x, y) knots.
double _interp(double x, List<List<double>> curve) {
  if (curve.isEmpty) return 0.0;
  if (x <= curve.first[0]) return curve.first[1];
  if (x >= curve.last[0]) return curve.last[1];
  for (var i = 1; i < curve.length; i++) {
    final x1 = curve[i][0];
    if (x <= x1) {
      final x0 = curve[i - 1][0];
      final y0 = curve[i - 1][1];
      final y1 = curve[i][1];
      final span = x1 - x0;
      if (span == 0) return y1;
      final f = (x - x0) / span;
      return y0 + (y1 - y0) * f;
    }
  }
  return curve.last[1];
}

/// HR-based stress subscore in [0, 100] (higher HR -> lower score, i.e. more
/// stress means a *lower* "calm" subscore). `offset` is the RHR baseline,
/// `scale` the RHR rolling std.
double hrSubScore(double hr, double offset, double scale) {
  if (scale == 0) return 0.0;
  final ratio = (hr - offset) / scale;
  final hrRaw = ratio < -4.0 ? 0.0 : min(ratio, 3.0) + 4.0; // -> [0, 7]
  final pct = _clamp(hrRaw / 7.0 * 100.0, 0.0, 100.0);
  return 100.0 - pct;
}

/// HRV-based stress subscore in [0, 100] via percentile rank in [distSorted]
/// (the user's recent SDNN distribution, ascending) mapped through [kHrvCurve].
double hrvSubScore(double hrv, List<double> distSorted) {
  if (distSorted.isEmpty) return 0.0;
  var rank = 0;
  for (final d in distSorted) {
    if (d <= hrv) rank++;
  }
  final percentile = rank / distSorted.length;
  return _interp(percentile, kHrvCurve);
}

/// Stress score (0 = max stress, 100 = calm), blended 0.4*HR + 0.6*HRV when an
/// HRV distribution is available, else the HR subscore alone.
double stressScore(
  double hr,
  double hrv,
  double hrOffset,
  double hrScale,
  List<double> hrvDist,
) {
  final hrS = hrSubScore(hr, hrOffset, hrScale);
  if (hrvDist.isEmpty) return max(hrS, 0.0);
  return max(hrS * kStressWHr + hrvSubScore(hrv, hrvDist) * kStressWHrv, 0.0);
}

/// Map a stress score to its band label.
String stressBand(double score) {
  if (score < kStressLowCutoff) return 'low';
  if (score < kStressHighCutoff) return 'medium';
  return 'high';
}

// ---------------------------------------------------------------------------
// ENERGY BANK
// ---------------------------------------------------------------------------

/// Per-night energy delta given that night's recovery and strain.
/// charge = recovery/100*20 (or 8 if recovery null);
/// drain  = strain*2        (or 16 if strain null).
double energyDelta(double? recovery, double? strain) {
  final charge = recovery != null ? recovery / 100.0 * 20.0 : 8.0;
  final drain = strain != null ? strain * 2.0 : 16.0;
  return charge - drain;
}

/// Simulate the energy bank level across an ordered series of nights.
///
/// Starts at 70 and applies [energyDelta] per night, clamped to [0, 100].
/// [recoveries] and [strains] must be the same length and chronological.
/// Returns the final level (the current energy reading).
double simulateEnergy(List<double?> recoveries, List<double?> strains) {
  var level = 70.0;
  final n = min(recoveries.length, strains.length);
  for (var i = 0; i < n; i++) {
    level += energyDelta(recoveries[i], strains[i]);
    level = _clamp(level, 0.0, 100.0);
  }
  return level;
}
