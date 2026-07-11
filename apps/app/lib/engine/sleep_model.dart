/// On-device ML sleep stager — a faithful port of the Python `algo12` model
/// (a LightGBM gradient-boosted ensemble + 4-state Viterbi decode), restricted
/// to features reproducible in pure Dart (no scipy Welch PSD / sample-entropy /
/// PPG / skin-temp). Leave-one-night-out CV on 78 Whoop nights: ~76% 4-stage
/// accuracy with Deep and REM both materially present (vs the old heuristic's
/// ~37% / near-zero Deep+REM collapse).
///
/// The model artifact lives in `assets/sleep_model.json` (exported by
/// `algorithms/algo12_seq/export_ondevice.py`): three LightGBM tree ensembles
/// (`base4` 4-class, `gate_awake` binary, `gate_rem` binary) plus the decode
/// parameters and the night-level transition / init log-priors.
///
/// Inference (mirrors `decode_v3.py` `em_mode=gate_prob`):
///   1. per 2-min window (1-min stride) build 101 features + 13 per-night
///      z-scored features  (see [MlFeatures]),
///   2. base4 softmax posterior p4, awake-gate prob pa, rem-gate prob pr,
///   3. symmetric EWMA-smooth pr along the night (REM clusters late),
///   4. gate-driven 4-prob emission (gates get authority over p4),
///   5. 4-state Viterbi with the learned transition matrix.
///
/// Stage ints: 0=Awake, 1=Light, 2=Deep, 3=REM (matches SleepSegment.stage).
library;

import 'dart:convert';
import 'dart:math';

import 'package:flutter/services.dart' show rootBundle;

import '../models/night.dart';
import '../models/sensor_record.dart';
import 'ml_features.dart';

/// A single decision-tree node: either a leaf (value) or a split.
class _Node {
  final bool isLeaf;
  final double value; // leaf output
  final int feature;
  final double threshold;
  final bool defaultLeft; // direction for NaN
  final _Node? left;
  final _Node? right;

  const _Node.leaf(this.value)
      : isLeaf = true,
        feature = -1,
        threshold = 0,
        defaultLeft = true,
        left = null,
        right = null;

  const _Node.split(
    this.feature,
    this.threshold,
    this.defaultLeft,
    this.left,
    this.right,
  )   : isLeaf = false,
        value = 0;

  static _Node fromJson(Map<String, dynamic> j) {
    if (j.containsKey('v')) {
      return _Node.leaf((j['v'] as num).toDouble());
    }
    return _Node.split(
      (j['f'] as num).toInt(),
      (j['t'] as num).toDouble(),
      (j['dl'] as num).toInt() == 1,
      _Node.fromJson(Map<String, dynamic>.from(j['l'] as Map)),
      _Node.fromJson(Map<String, dynamic>.from(j['r'] as Map)),
    );
  }

  /// LightGBM decision: go left when `feature <= threshold` (or NaN+default).
  double eval(List<double> x) {
    var n = this;
    while (!n.isLeaf) {
      final v = x[n.feature];
      final goLeft = v.isNaN ? n.defaultLeft : v <= n.threshold;
      n = (goLeft ? n.left : n.right)!;
    }
    return n.value;
  }
}

/// The loaded sleep-staging model. Load once via [load]; reuse for every night.
class SleepModel {
  SleepModel._(
    this.featureNames,
    this.znightCols,
    this._base4,
    this._gateAwake,
    this._gateRem,
    this.nClass,
    this.gateW,
    this.temp,
    this.awBoost,
    this.remBoost,
    this.remAlpha,
    this._logTrans,
    this._logInit,
  );

  final List<String> featureNames; // base feature order (101)
  final List<String> znightCols; // per-night z-scored (appended)
  final List<List<_Node>> _base4; // [class][tree]
  final List<_Node> _gateAwake;
  final List<_Node> _gateRem;
  final int nClass;
  final double gateW, temp, awBoost, remBoost, remAlpha;
  final List<List<double>> _logTrans; // 4x4
  final List<double> _logInit; // 4

  static SleepModel? _instance;
  static bool _tried = false;

  /// The loaded singleton, or null if not loaded / load failed.
  static SleepModel? get instance => _instance;

  /// Load the bundled model asset once. Safe to call repeatedly; subsequent
  /// calls are no-ops. Returns the instance, or null if the asset is missing
  /// or malformed (caller should then fall back to the heuristic).
  static Future<SleepModel?> load() async {
    if (_tried) return _instance;
    _tried = true;
    try {
      final raw = await rootBundle.loadString('assets/sleep_model.json');
      final j = json.decode(raw) as Map<String, dynamic>;

      List<_Node> trees(Map<String, dynamic> m) => [
            for (final t in (m['trees'] as List))
              _Node.fromJson(Map<String, dynamic>.from(t as Map)),
          ];

      final base4Raw = Map<String, dynamic>.from(j['base4'] as Map);
      final nClass = (base4Raw['n_class'] as num).toInt();
      final allBaseTrees = trees(base4Raw);
      // LightGBM multiclass: tree i -> class (i % nClass).
      final perClass = List.generate(nClass, (_) => <_Node>[]);
      for (var i = 0; i < allBaseTrees.length; i++) {
        perClass[i % nClass].add(allBaseTrees[i]);
      }

      final dec = Map<String, dynamic>.from(j['decode'] as Map);
      List<List<double>> mat(dynamic m) => [
            for (final row in (m as List))
              [for (final v in (row as List)) (v as num).toDouble()],
          ];

      _instance = SleepModel._(
        [for (final s in (j['features'] as List)) s as String],
        [for (final s in (j['znight_cols'] as List)) s as String],
        perClass,
        trees(Map<String, dynamic>.from(j['gate_awake'] as Map)),
        trees(Map<String, dynamic>.from(j['gate_rem'] as Map)),
        nClass,
        (dec['gate_w'] as num).toDouble(),
        (dec['temp'] as num).toDouble(),
        (dec['aw_boost'] as num).toDouble(),
        (dec['rem_boost'] as num).toDouble(),
        (dec['rem_alpha'] as num).toDouble(),
        mat(dec['log_trans']),
        [for (final v in (dec['log_init'] as List)) (v as num).toDouble()],
      );
      return _instance;
    } catch (_) {
      _instance = null;
      return null;
    }
  }

  static double _sigmoid(double x) => 1.0 / (1.0 + exp(-x));

  /// base4 raw scores -> softmax probability over [nClass].
  List<double> _base4Proba(List<double> x) {
    final raw = List<double>.filled(nClass, 0.0);
    for (var c = 0; c < nClass; c++) {
      var s = 0.0;
      for (final t in _base4[c]) {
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

  double _gateProba(List<_Node> trees, List<double> x) {
    var s = 0.0;
    for (final t in trees) {
      s += t.eval(x);
    }
    return _sigmoid(s);
  }

  /// Stage one night. [recs] are this night's raw records (chronological);
  /// [startMs]/[endMs] are the in-bed span the caller already chose. Returns
  /// per-window (start-ms, stage) or empty if too little data.
  List<SleepSegment> stage(List<SensorRecord> recs, int startMs, int endMs) {
    final built = MlFeatures.build(recs, startMs, endMs, featureNames, znightCols);
    if (built.rows.length < 3) return const [];
    final X = built.rows;
    final n = X.length;

    final p4 = List.generate(n, (i) => _base4Proba(X[i]));
    final pa = List.generate(n, (i) => _gateProba(_gateAwake, X[i]));
    final pr = List.generate(n, (i) => _gateProba(_gateRem, X[i]));

    // Symmetric EWMA on the REM-gate prob along the night (decode_v3).
    final prS = remAlpha > 0 && n > 1 ? _ewmaSym(pr, remAlpha) : pr;

    final logEm = _buildEmissions(p4, pa, prS);
    final path = _viterbi(logEm);

    // Emit contiguous segments over the 1-min-stride window starts.
    return _toSegments(built.windowStartMs, path);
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

  /// gate_prob emission build (mirror of decode_v3.build_emissions).
  List<List<double>> _buildEmissions(
      List<List<double>> p4, List<double> pa, List<double> pr) {
    const eps = 1e-6;
    final n = p4.length;
    final w = gateW / (1.0 + gateW);
    final em = List.generate(n, (_) => List<double>.filled(4, 0.0));
    for (var i = 0; i < n; i++) {
      // normalize p4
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
      // light:deep split from p4
      var ldSum = q[1] + q[2];
      if (ldSum < 1e-10) ldSum = 1e-10;
      final ld0 = q[1] / ldSum;
      final ld1 = q[2] / ldSum;
      // gate-driven 4-prob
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

  /// Standard 4-state Viterbi with the learned log transition + init.
  List<int> _viterbi(List<List<double>> logEm) {
    final n = logEm.length;
    final V = List.generate(n, (_) => List<double>.filled(4, 0.0));
    final bp = List.generate(n, (_) => List<int>.filled(4, 0));
    for (var j = 0; j < 4; j++) {
      V[0][j] = _logInit[j] + logEm[0][j];
    }
    for (var t = 1; t < n; t++) {
      for (var j = 0; j < 4; j++) {
        var bestK = 0;
        var best = V[t - 1][0] + _logTrans[0][j];
        for (var k = 1; k < 4; k++) {
          final cand = V[t - 1][k] + _logTrans[k][j];
          if (cand > best) {
            best = cand;
            bestK = k;
          }
        }
        V[t][j] = best + logEm[t][j];
        bp[t][j] = bestK;
      }
    }
    final path = List<int>.filled(n, 0);
    var last = 0;
    var lastV = V[n - 1][0];
    for (var j = 1; j < 4; j++) {
      if (V[n - 1][j] > lastV) {
        lastV = V[n - 1][j];
        last = j;
      }
    }
    path[n - 1] = last;
    for (var t = n - 2; t >= 0; t--) {
      path[t] = bp[t + 1][path[t + 1]];
    }
    return path;
  }

  /// Convert per-window (1-min stride, 2-min window) stage labels into merged
  /// segments. Windows overlap; we attribute each window to its 1-min stride
  /// slot [start, start+60s) so the hypnogram has no double-counted minutes.
  List<SleepSegment> _toSegments(List<int> starts, List<int> stages) {
    final out = <SleepSegment>[];
    if (starts.isEmpty) return out;
    const slotMs = 60000; // 1-min stride slot
    var runStage = stages[0];
    var runStart = starts[0];
    var runEnd = starts[0] + slotMs;
    for (var i = 1; i < starts.length; i++) {
      final s = starts[i];
      // contiguous if this window's slot abuts the running end
      if (stages[i] == runStage && s <= runEnd) {
        runEnd = s + slotMs;
      } else {
        out.add(SleepSegment(runStage, runStart, runEnd));
        runStage = stages[i];
        runStart = s;
        runEnd = s + slotMs;
      }
    }
    out.add(SleepSegment(runStage, runStart, runEnd));
    return out;
  }
}
