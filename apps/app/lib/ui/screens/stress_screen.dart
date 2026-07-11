import 'dart:math' as math;
import 'package:flutter/material.dart';

import '../../models/night.dart';
import '../../theme/gh_theme.dart';
import '../../widgets/gh/gh_common.dart';

/// Google-Health "Stress" detail screen (dark).
///
/// A semicircular gradient gauge (0–3 scale) with a needle, the big value +
/// band word, highest/lowest/average, a description, and a recent-nights trend.
/// Our stress is computed 0–100; shown here on the 0–3 scale (value/100*3).
class StressScreen extends StatelessWidget {
  final Night night;
  final List<Night> history;
  final VoidCallback onBack;
  final VoidCallback? onPrevDay;
  final VoidCallback? onNextDay;
  final bool isLatest;

  const StressScreen({
    super.key,
    required this.night,
    required this.history,
    required this.onBack,
    this.onPrevDay,
    this.onNextDay,
    this.isLatest = true,
  });

  static const double _scale = 3.0;

  @override
  Widget build(BuildContext context) {
    final s100 = night.stress; // 0–100 or null
    final hasData = s100 != null;
    final v = s100 == null ? null : (s100 / 100.0 * _scale).clamp(0.0, _scale);
    final band = night.stressBand ?? _bandOf(s100);
    final col = GHt.stressColor(band);

    // highest / lowest / average over the last 14 nights with data
    final idx = history.indexWhere((n) => n.date == night.date);
    final from = (idx < 0 ? history.length : idx + 1) - 14;
    final window = history
        .sublist(from.clamp(0, history.length), (idx < 0 ? history.length : idx + 1))
        .map((n) => n.stress)
        .whereType<double>()
        .toList();
    final hi = window.isEmpty ? null : window.reduce(math.max);
    final lo = window.isEmpty ? null : window.reduce(math.min);
    final avg = window.isEmpty ? null : window.reduce((a, b) => a + b) / window.length;
    String t3(double? x) =>
        x == null ? '—' : (x / 100 * _scale).toStringAsFixed(1).replaceAll('.', ',');

    return GHDetailScaffold(
      title: 'Stress',
      onBack: onBack,
      appBarActions: const [Icon(Icons.more_vert, color: GHt.text), SizedBox(width: 8)],
      dayLabel: ghDayLabel(night, isLatest),
      onPrevDay: onPrevDay,
      onNextDay: onNextDay,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          if (!hasData)
            const GHHeroValue(
              value: 'Keine Daten',
              dim: true,
              icon: Icons.bolt,
              iconColor: GHt.orange,
              caption: 'Keine Stressdaten für diesen Zeitraum',
            )
          else ...[
            Center(
              child: SizedBox(
                width: 280,
                height: 172,
                child: Stack(
                  alignment: Alignment.bottomCenter,
                  children: [
                    CustomPaint(
                      size: const Size(280, 156),
                      painter: _GaugePainter(value: v ?? 0, max: _scale),
                    ),
                    Positioned(
                      bottom: 4,
                      child: Column(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Text(
                            v!.toStringAsFixed(1).replaceAll('.', ','),
                            style: const TextStyle(
                                fontSize: 50,
                                fontWeight: FontWeight.w400,
                                height: 1.0,
                                color: GHt.text),
                          ),
                          Text(_bandWord(band).toUpperCase(),
                              style: TextStyle(
                                  fontSize: 13,
                                  fontWeight: FontWeight.w700,
                                  letterSpacing: 1,
                                  color: col)),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
            ),
            const Padding(
              padding: EdgeInsets.symmetric(horizontal: 18),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Text('0,0', style: TextStyle(color: GHt.textDim, fontSize: 12)),
                  Text('3,0', style: TextStyle(color: GHt.textDim, fontSize: 12)),
                ],
              ),
            ),
            const SizedBox(height: 20),
            GHStatRow(tiles: [
              GHStatTile(value: t3(hi), label: 'Höchster', valueColor: GHt.red),
              GHStatTile(value: t3(lo), label: 'Niedrigster', valueColor: GHt.teal),
              GHStatTile(value: t3(avg), label: 'Durchschnitt', valueColor: GHt.green),
            ]),
          ],
          GHSection(title: _headline(band), body: _describe(band)),
          GHSection(
            title: 'Letzte Nächte',
            child: SizedBox(
              height: 110,
              child: _Trend(history: history, current: night),
            ),
          ),
          const GHNote(
            text: 'Nächtlicher Stress aus HR + HRV gegen deine Baseline. Intraday-Verlauf folgt.',
          ),
        ],
      ),
    );
  }

  static String _bandOf(double? s) =>
      s == null ? 'low' : (s < 34 ? 'low' : (s < 67 ? 'medium' : 'high'));
  static String _bandWord(String b) =>
      b == 'high' ? 'Hoch' : (b == 'medium' ? 'Mittel' : 'Niedrig');
  static String _headline(String b) => b == 'high'
      ? 'Hoher Stress'
      : (b == 'medium' ? 'Mittlerer Stress' : 'Wenig Stress');
  static String _describe(String b) => b == 'high'
      ? 'Dein Körper zeigt ein hohes Stresslevel. Dein Herz-Kreislauf-System ist '
          'aktiviert — plane Erholung und ruhige Phasen ein.'
      : (b == 'medium'
          ? 'Dein Stresslevel ist moderat. Achte auf Pausen und ausreichend Schlaf, '
              'um es niedrig zu halten.'
          : 'Dein Körper zeigt ein niedriges Stresslevel. Dein Herz-Kreislauf-System ist '
              'stabil und ruhig und befindet sich nahezu im Ruhezustand.');
}

class _GaugePainter extends CustomPainter {
  final double value;
  final double max;
  _GaugePainter({required this.value, required this.max});

  @override
  void paint(Canvas canvas, Size size) {
    final c = Offset(size.width / 2, size.height);
    final r = size.width / 2 - 14;
    final rect = Rect.fromCircle(center: c, radius: r);
    const stroke = 16.0;

    final track = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = stroke
      ..strokeCap = StrokeCap.round
      ..color = GHt.tile2;
    canvas.drawArc(rect, math.pi, math.pi, false, track);

    final sweep = (value / max).clamp(0.0, 1.0) * math.pi;
    final grad = SweepGradient(
      startAngle: math.pi,
      endAngle: 2 * math.pi,
      colors: const [GHt.blue, GHt.green, GHt.yellow, GHt.orange],
      stops: const [0.0, 0.45, 0.75, 1.0],
    );
    final arc = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = stroke
      ..strokeCap = StrokeCap.round
      ..shader = grad.createShader(rect);
    canvas.drawArc(rect, math.pi, sweep, false, arc);

    final a = math.pi + (value / max).clamp(0.0, 1.0) * math.pi;
    final tip = Offset(c.dx + r * math.cos(a), c.dy + r * math.sin(a));
    final base1 = Offset(
        c.dx + 9 * math.cos(a + math.pi / 2), c.dy + 9 * math.sin(a + math.pi / 2));
    final base2 = Offset(
        c.dx + 9 * math.cos(a - math.pi / 2), c.dy + 9 * math.sin(a - math.pi / 2));
    final needlePaint = Paint()..color = GHt.text;
    canvas.drawPath(
        Path()
          ..moveTo(base1.dx, base1.dy)
          ..lineTo(tip.dx, tip.dy)
          ..lineTo(base2.dx, base2.dy)
          ..close(),
        needlePaint);
    canvas.drawCircle(c, 11, needlePaint);
    canvas.drawCircle(c, 5, Paint()..color = GHt.bg);
  }

  @override
  bool shouldRepaint(covariant _GaugePainter o) => o.value != value;
}

class _Trend extends StatelessWidget {
  final List<Night> history;
  final Night current;
  const _Trend({required this.history, required this.current});

  @override
  Widget build(BuildContext context) {
    final idx = history.indexWhere((n) => n.date == current.date);
    final end = idx < 0 ? history.length : idx + 1;
    final start = (end - 21).clamp(0, history.length);
    final slice = history.sublist(start, end);
    final bars = <Widget>[];
    for (final n in slice) {
      final s = n.stress;
      final h = s == null ? 0.0 : (s / 100).clamp(0.02, 1.0);
      final isCur = n.date == current.date;
      final col = isCur
          ? GHt.text
          : GHt.stressColor(s == null ? 'low' : (s < 34 ? 'low' : (s < 67 ? 'medium' : 'high')));
      bars.add(Expanded(
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 1.5),
          child: Align(
            alignment: Alignment.bottomCenter,
            child: FractionallySizedBox(
              heightFactor: h,
              child: Container(
                decoration: BoxDecoration(
                  color: s == null ? GHt.tile2 : col,
                  borderRadius: BorderRadius.circular(3),
                ),
              ),
            ),
          ),
        ),
      ));
    }
    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: GHt.tile,
        borderRadius: BorderRadius.circular(GHt.rTile),
      ),
      child: Row(crossAxisAlignment: CrossAxisAlignment.end, children: bars),
    );
  }
}
