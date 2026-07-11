import 'package:flutter/material.dart';
import '../../models/night.dart';
import '../../theme/gh_theme.dart';
import '../../widgets/gh/gh_common.dart';

/// Google-Health single-vital detail screen (dark).
///
/// One vital's full-history bar chart + stats. [metricKey] ∈
/// sdnn|rmssd|rhr|hrn|hrmin|temp|spo2|lfhf|stress.
class MetricDetailScreen extends StatelessWidget {
  final String metricKey;
  final Night night;
  final List<Night> history;
  final VoidCallback onBack;
  final VoidCallback? onPrevDay;
  final VoidCallback? onNextDay;
  final bool isLatest;

  const MetricDetailScreen({
    super.key,
    required this.metricKey,
    required this.night,
    required this.history,
    required this.onBack,
    this.onPrevDay,
    this.onNextDay,
    this.isLatest = true,
  });

  // [label, unit, decimals, accent]
  static const _labels = <String, List<dynamic>>{
    'sdnn': ['HRV (SDNN)', 'ms', 0, GHt.teal],
    'rmssd': ['HRV (RMSSD)', 'ms', 0, GHt.teal],
    'rhr': ['Ruhepuls', 'bpm', 0, GHt.red],
    'hrn': ['Mittlere HF', 'bpm', 0, GHt.orange],
    'hrmin': ['Minimale HF', 'bpm', 0, GHt.blue],
    'temp': ['Hauttemperatur', '°C', 2, GHt.yellow],
    'spo2': ['SpO₂', '%', 0, GHt.blue],
    'lfhf': ['LF/HF', '', 2, GHt.purple],
  };

  double? _get(Night n) {
    switch (metricKey) {
      case 'sdnn':
        return n.sdnn;
      case 'rmssd':
        return n.rmssd;
      case 'rhr':
        return n.rhr;
      case 'hrn':
        return n.hrn;
      case 'hrmin':
        return n.hrMin;
      case 'temp':
        return n.temp;
      case 'spo2':
        return n.spo2;
      case 'lfhf':
        return n.lfhf;
      default:
        return null;
    }
  }

  @override
  Widget build(BuildContext context) {
    final meta = _labels[metricKey] ?? ['Wert', '', 0, GHt.blue];
    final lab = meta[0] as String;
    final unit = meta[1] as String;
    final dp = meta[2] as int;
    final accent = meta[3] as Color;

    final v = _get(night);
    final hasData = v != null;

    final all = history.map(_get).whereType<double>().toList();
    final histHas = all.isNotEmpty;
    final mn = histHas ? all.reduce((a, b) => a < b ? a : b) : 0.0;
    final mx = histHas ? all.reduce((a, b) => a > b ? a : b) : 1.0;
    final av = histHas ? all.reduce((a, b) => a + b) / all.length : null;
    final pad = (mx - mn) * 0.08;
    final lo = mn - pad, hi = mx + pad;

    // 14-night trailing baseline.
    final idx = history.indexWhere((n) => n.date == night.date);
    final i = idx < 0 ? history.length : idx;
    final blVals = <double>[];
    for (var j = (i - 14).clamp(0, history.length); j < i; j++) {
      final x = _get(history[j]);
      if (x != null) blVals.add(x);
    }
    final bl = blVals.isEmpty ? null : blVals.reduce((a, b) => a + b) / blVals.length;

    final bars = [
      for (final n in history) GHBar(_get(n), highlight: n.date == night.date),
    ];

    return GHDetailScaffold(
      title: lab,
      onBack: onBack,
      appBarActions: const [Icon(Icons.more_vert, color: GHt.text), SizedBox(width: 8)],
      dayLabel: ghDayLabel(night, isLatest),
      onPrevDay: onPrevDay,
      onNextDay: onNextDay,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          GHHeroValue(
            value: hasData ? '${_fmt(v, dp)}${unit.isEmpty ? '' : ' $unit'}' : 'Keine Daten',
            dim: !hasData,
            caption: hasData ? null : 'Keine Daten für diesen Zeitraum',
          ),
          if (histHas)
            GHSection(
              title: 'Verlauf',
              child: GHMiniBars(
                bars: bars,
                min: lo,
                max: hi,
                accent: accent,
                leftCap: history.isNotEmpty ? history.first.date : '',
                rightCap: history.isNotEmpty ? history.last.date : '',
                centerCap: av == null ? null : 'Ø ${_fmt(av, dp)}',
              ),
            ),
          if (histHas) ...[
            const SizedBox(height: 16),
            GHStatRow(tiles: [
              GHStatTile(value: _fmt(bl, dp), label: '14-Nächte-Ø'),
              GHStatTile(
                  value: '${_fmt(mn, dp)}–${_fmt(mx, dp)}', label: 'Spanne'),
            ]),
          ],
        ],
      ),
    );
  }
}

String _fmt(num? v, int d) => v == null ? '—' : v.toDouble().toStringAsFixed(d);
