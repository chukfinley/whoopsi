// Standalone Dart validator for the on-device sleep stager.
//
// Imports the REAL app/lib/engine/ml_features.dart (so the imputation fix is
// exercised exactly as on-device) + the real SensorRecord/SleepSegment models,
// and vendors the model inference from sleep_model.dart (tree-walk + gate_prob
// emissions + EWMA + Viterbi) reading the JSON asset from disk (rootBundle is
// Flutter-only, so we read the file directly — the inference math is copied 1:1).
//
// Usage:
//   dart algorithms/algo12_seq/dart_runner.dart <night.json> [night2.json ...]
// Prints per-night: emitted windows, in-bed-span windows, coverage %, and the
// A/L/D/R stage distribution after Viterbi.

import 'dart:convert';
import 'dart:io';
import 'dart:math';

import '../../app/lib/engine/ml_features.dart';
import '../../app/lib/models/sensor_record.dart';
import '../../app/lib/models/night.dart';

const int slotMs = 60000;

double _sigmoid(double x) => 1.0 / (1.0 + exp(-x));

class Tree {
  final Map<String, dynamic> root;
  Tree(this.root);
  double eval(List<double> x) {
    var n = root;
    while (!n.containsKey('v')) {
      final v = x[(n['f'] as num).toInt()];
      final goLeft =
          v.isNaN ? (n['dl'] as num).toInt() == 1 : v <= (n['t'] as num).toDouble();
      n = Map<String, dynamic>.from((goLeft ? n['l'] : n['r']) as Map);
    }
    return (n['v'] as num).toDouble();
  }
}

void main(List<String> args) {
  final modelFile = File('apps/app/assets/sleep_model.json');
  final j = json.decode(modelFile.readAsStringSync()) as Map<String, dynamic>;
  final featureNames = [for (final s in (j['features'] as List)) s as String];
  final znightCols = [for (final s in (j['znight_cols'] as List)) s as String];

  List<Tree> trees(Map<String, dynamic> m) =>
      [for (final t in (m['trees'] as List)) Tree(Map<String, dynamic>.from(t as Map))];

  final base4Raw = Map<String, dynamic>.from(j['base4'] as Map);
  final nClass = (base4Raw['n_class'] as num).toInt();
  final allBase = trees(base4Raw);
  final perClass = List.generate(nClass, (_) => <Tree>[]);
  for (var i = 0; i < allBase.length; i++) {
    perClass[i % nClass].add(allBase[i]);
  }
  final gateAwake = trees(Map<String, dynamic>.from(j['gate_awake'] as Map));
  final gateRem = trees(Map<String, dynamic>.from(j['gate_rem'] as Map));
  final dec = Map<String, dynamic>.from(j['decode'] as Map);
  final gateW = (dec['gate_w'] as num).toDouble();
  final temp = (dec['temp'] as num).toDouble();
  final awBoost = (dec['aw_boost'] as num).toDouble();
  final remBoost = (dec['rem_boost'] as num).toDouble();
  final remAlpha = (dec['rem_alpha'] as num).toDouble();
  final logTrans = [
    for (final row in (dec['log_trans'] as List))
      [for (final v in (row as List)) (v as num).toDouble()],
  ];
  final logInit = [for (final v in (dec['log_init'] as List)) (v as num).toDouble()];

  for (final path in args) {
    final obj = json.decode(File(path).readAsStringSync()) as Map<String, dynamic>;
    final startMs = (obj['startMs'] as num).toInt();
    final endMs = (obj['endMs'] as num).toInt();
    final recs = [
      for (final r in (obj['recs'] as List))
        SensorRecord(
          timestamp: (r['t'] as num).toInt(),
          heartRate: (r['hr'] as num).toInt(),
          rr1Ms: (r['rr1'] as num).toInt(),
          rr2Ms: 0,
          rr3Ms: 0,
          accelX: (r['ax'] as num).toDouble(),
          accelY: (r['ay'] as num).toDouble(),
          accelZ: (r['az'] as num).toDouble(),
          gyro: (r['gy'] as num).toDouble(),
          spo2: 0,
        ),
    ];
    final built = MlFeatures.build(recs, startMs, endMs, featureNames, znightCols);
    final spanWindows = ((endMs - startMs) ~/ slotMs) - 1; // ~stride windows in span
    if (built.rows.length < 3) {
      print('${obj['date']}: <3 rows, no staging');
      continue;
    }
    final X = built.rows;
    final n = X.length;
    final p4 = [for (var i = 0; i < n; i++) _base4Proba(perClass, nClass, X[i])];
    final pa = [for (var i = 0; i < n; i++) _gateProba(gateAwake, X[i])];
    var pr = [for (var i = 0; i < n; i++) _gateProba(gateRem, X[i])];
    if (remAlpha > 0 && n > 1) pr = _ewmaSym(pr, remAlpha);
    final em = _buildEmissions(p4, pa, pr, gateW, temp, awBoost, remBoost);
    final path2 = _viterbi(em, logTrans, logInit);
    final counts = List.filled(4, 0);
    for (final s in path2) {
      counts[s]++;
    }
    final tot = path2.length;
    String pct(int c) => (100 * counts[c] / tot).toStringAsFixed(0).padLeft(3);
    final cov = (100 * n / spanWindows).toStringAsFixed(1);

    // Score vs per-second GT (majority over each 120s window).
    var accStr = '   n/a';
    if (obj.containsKey('gtPerSec')) {
      final gtStart = (obj['gtStartSec'] as num).toInt();
      final gtArr = [for (final v in (obj['gtPerSec'] as List)) (v as num).toInt()];
      var correct = 0, scored = 0;
      for (var i = 0; i < n; i++) {
        final ws = built.windowStartMs[i] ~/ 1000;
        final vote = List.filled(4, 0);
        for (var s = ws; s < ws + 120; s++) {
          final idx = s - gtStart;
          if (idx >= 0 && idx < gtArr.length && gtArr[idx] >= 0) {
            vote[gtArr[idx]]++;
          }
        }
        var maj = -1, best = 0;
        for (var c = 0; c < 4; c++) {
          if (vote[c] > best) {
            best = vote[c];
            maj = c;
          }
        }
        if (maj >= 0) {
          scored++;
          if (path2[i] == maj) correct++;
        }
      }
      accStr = scored > 0
          ? '${(100 * correct / scored).toStringAsFixed(1).padLeft(5)}%'
          : '   n/a';
    }
    print('${obj['date']}: emitted=$n span~=$spanWindows cover=$cov%  '
        'A/L/D/R = ${pct(0)}/${pct(1)}/${pct(2)}/${pct(3)}  acc=$accStr  '
        '(recs=${recs.length})');
  }
}

List<double> _base4Proba(List<List<Tree>> per, int nClass, List<double> x) {
  final raw = List<double>.filled(nClass, 0.0);
  for (var c = 0; c < nClass; c++) {
    var s = 0.0;
    for (final t in per[c]) {
      s += t.eval(x);
    }
    raw[c] = s;
  }
  var mx = raw[0];
  for (final v in raw) {
    if (v > mx) mx = v;
  }
  var sum = 0.0;
  final out = List<double>.filled(nClass, 0.0);
  for (var c = 0; c < nClass; c++) {
    out[c] = exp(raw[c] - mx);
    sum += out[c];
  }
  for (var c = 0; c < nClass; c++) {
    out[c] /= sum;
  }
  return out;
}

double _gateProba(List<Tree> trees, List<double> x) {
  var s = 0.0;
  for (final t in trees) {
    s += t.eval(x);
  }
  return _sigmoid(s);
}

List<double> _ewmaSym(List<double> p, double a) {
  final n = p.length;
  final f = List<double>.filled(n, 0.0);
  final b = List<double>.filled(n, 0.0);
  f[0] = p[0];
  for (var i = 1; i < n; i++) {
    f[i] = a * p[i] + (1 - a) * f[i - 1];
  }
  b[n - 1] = p[n - 1];
  for (var i = n - 2; i >= 0; i--) {
    b[i] = a * p[i] + (1 - a) * b[i + 1];
  }
  return [for (var i = 0; i < n; i++) 0.5 * (f[i] + b[i])];
}

List<List<double>> _buildEmissions(List<List<double>> p4, List<double> pa,
    List<double> pr, double gateW, double temp, double awBoost, double remBoost) {
  const eps = 1e-6;
  final n = p4.length;
  final w = gateW / (1.0 + gateW);
  final em = List.generate(n, (_) => List<double>.filled(4, 0.0));
  for (var i = 0; i < n; i++) {
    final q = List<double>.filled(4, 0.0);
    var qs = 0.0;
    for (var c = 0; c < 4; c++) {
      q[c] = p4[i][c].clamp(eps, 1.0);
      qs += q[c];
    }
    for (var c = 0; c < 4; c++) {
      q[c] /= qs;
    }
    final ga = pa[i].clamp(1e-4, 1 - 1e-4);
    final gr = pr[i].clamp(1e-4, 1 - 1e-4);
    var ldSum = q[1] + q[2];
    if (ldSum < 1e-10) ldSum = 1e-10;
    final ld0 = q[1] / ldSum;
    final ld1 = q[2] / ldSum;
    final rest = (1 - ga) * (1 - gr);
    final gp = <double>[ga, rest * ld0, rest * ld1, (1 - ga) * gr];
    var gpSum = 0.0;
    for (var c = 0; c < 4; c++) {
      gp[c] = gp[c].clamp(eps, 1.0);
      gpSum += gp[c];
    }
    for (var c = 0; c < 4; c++) {
      gp[c] /= gpSum;
    }
    for (var c = 0; c < 4; c++) {
      em[i][c] = (1 - w) * log(q[c]) + w * log(gp[c]);
    }
    em[i][0] += log(awBoost);
    em[i][3] += log(remBoost);
    final t = temp < 1e-3 ? 1e-3 : temp;
    for (var c = 0; c < 4; c++) {
      em[i][c] /= t;
    }
  }
  return em;
}

List<int> _viterbi(
    List<List<double>> logEm, List<List<double>> logTrans, List<double> logInit) {
  final n = logEm.length;
  final V = List.generate(n, (_) => List<double>.filled(4, 0.0));
  final bp = List.generate(n, (_) => List<int>.filled(4, 0));
  for (var jx = 0; jx < 4; jx++) {
    V[0][jx] = logInit[jx] + logEm[0][jx];
  }
  for (var t = 1; t < n; t++) {
    for (var jx = 0; jx < 4; jx++) {
      var bestK = 0;
      var best = V[t - 1][0] + logTrans[0][jx];
      for (var k = 1; k < 4; k++) {
        final cand = V[t - 1][k] + logTrans[k][jx];
        if (cand > best) {
          best = cand;
          bestK = k;
        }
      }
      V[t][jx] = best + logEm[t][jx];
      bp[t][jx] = bestK;
    }
  }
  final path = List<int>.filled(n, 0);
  var last = 0;
  var lastV = V[n - 1][0];
  for (var jx = 1; jx < 4; jx++) {
    if (V[n - 1][jx] > lastV) {
      lastV = V[n - 1][jx];
      last = jx;
    }
  }
  path[n - 1] = last;
  for (var t = n - 2; t >= 0; t--) {
    path[t] = bp[t + 1][path[t + 1]];
  }
  return path;
}
