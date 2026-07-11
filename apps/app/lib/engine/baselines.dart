/// Personal rolling baselines over a chronological history of nightly values.
///
/// These give the app its "learns over time" behaviour: HRV/RHR baselines and
/// adaptive scales are computed from each user's own recent history rather than
/// fixed population constants. All helpers are null-safe and degrade gracefully
/// when history is sparse (fresh install).
library;

import 'dart:math';

/// Mean of the last [k] non-null values strictly before [upToIndexExclusive].
///
/// Returns null if no non-null values exist in that window. Walks backwards so
/// the most recent nights dominate; older history beyond [k] is ignored.
double? rollingMean(
  List<double?> series,
  int upToIndexExclusive, {
  int k = 14,
}) {
  if (series.isEmpty || upToIndexExclusive <= 0) return null;
  final upper = min(upToIndexExclusive, series.length);
  final vals = <double>[];
  for (var i = upper - 1; i >= 0 && vals.length < k; i--) {
    final v = series[i];
    if (v != null) vals.add(v);
  }
  if (vals.isEmpty) return null;
  var s = 0.0;
  for (final v in vals) {
    s += v;
  }
  return s / vals.length;
}

/// Population std of the last [k] non-null values strictly before [idx].
///
/// Requires at least 3 points to be meaningful; otherwise falls back to
/// [globalStdValue]. The result is clamped to be at least [floor] so the scale
/// never collapses to ~0 (which would make subscores hypersensitive).
double rollingStd(
  List<double?> series,
  int idx, {
  int k = 14,
  required double globalStdValue,
  required double floor,
}) {
  final upper = min(max(idx, 0), series.length);
  final vals = <double>[];
  for (var i = upper - 1; i >= 0 && vals.length < k; i--) {
    final v = series[i];
    if (v != null) vals.add(v);
  }
  double std;
  if (vals.length >= 3) {
    var s = 0.0;
    for (final v in vals) {
      s += v;
    }
    final m = s / vals.length;
    var acc = 0.0;
    for (final v in vals) {
      final d = v - m;
      acc += d * d;
    }
    final variance = acc / vals.length;
    std = variance > 0 ? sqrt(variance) : 0.0;
  } else {
    std = globalStdValue;
  }
  return max(std, floor);
}

/// Population std over all non-null values in [series], clamped to >= [floor].
double globalStd(List<double?> series, double floor) {
  final vals = <double>[];
  for (final v in series) {
    if (v != null) vals.add(v);
  }
  if (vals.length < 2) return floor;
  var s = 0.0;
  for (final v in vals) {
    s += v;
  }
  final m = s / vals.length;
  var acc = 0.0;
  for (final v in vals) {
    final d = v - m;
    acc += d * d;
  }
  final variance = acc / vals.length;
  final std = variance > 0 ? sqrt(variance) : 0.0;
  return max(std, floor);
}
