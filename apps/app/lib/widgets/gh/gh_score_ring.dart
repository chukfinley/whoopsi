import 'dart:math' as math;
import 'package:flutter/material.dart';
import '../../theme/gh_theme.dart';

/// The big circular score ring on the Google Health "Heute" tab.
///
/// A thick rounded arc on a dark track with the metric name wrapped around /
/// centered, a large percentage value and a status caption. Faithful to the
/// "Wöchentl. Cardio … 0% … Wird kalibriert" hero ring.
class GHScoreRing extends StatelessWidget {
  /// 0..1 fill fraction. null → fully un-filled "calibrating" ring.
  final double? value;
  final String centerValue; // e.g. "0%"
  final String caption; // e.g. "Wird kalibriert"
  final String title; // e.g. "Wöchentl. Cardio"
  final Color color;
  final double size;
  final VoidCallback? onTap;

  const GHScoreRing({
    super.key,
    required this.value,
    required this.centerValue,
    required this.caption,
    required this.title,
    this.color = GHt.blue,
    this.size = 150,
    this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      onTap: onTap,
      child: SizedBox(
        width: size,
        height: size,
        child: CustomPaint(
          painter: _RingPainter(value: value, color: color),
          child: Padding(
            padding: EdgeInsets.all(size * 0.16),
            child: Center(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Text(
                    title,
                    textAlign: TextAlign.center,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(
                      fontSize: 11,
                      height: 1.1,
                      fontWeight: FontWeight.w500,
                      color: GHt.textDim,
                    ),
                  ),
                  const SizedBox(height: 4),
                  Text(
                    centerValue,
                    style: const TextStyle(
                      fontSize: 26,
                      fontWeight: FontWeight.w500,
                      color: GHt.text,
                      height: 1.0,
                    ),
                  ),
                  const SizedBox(height: 2),
                  Text(
                    caption,
                    textAlign: TextAlign.center,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(
                      fontSize: 9.5,
                      height: 1.1,
                      color: GHt.textFaint,
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _RingPainter extends CustomPainter {
  final double? value;
  final Color color;
  _RingPainter({required this.value, required this.color});

  @override
  void paint(Canvas canvas, Size size) {
    final stroke = size.width * 0.10;
    final rect = Offset.zero & size;
    final center = rect.center;
    final radius = (size.width - stroke) / 2;

    final track = Paint()
      ..color = GHt.tile2
      ..style = PaintingStyle.stroke
      ..strokeWidth = stroke
      ..strokeCap = StrokeCap.round;
    canvas.drawCircle(center, radius, track);

    final v = (value ?? 0).clamp(0.0, 1.0);
    if (v > 0) {
      final arc = Paint()
        ..color = color
        ..style = PaintingStyle.stroke
        ..strokeWidth = stroke
        ..strokeCap = StrokeCap.round;
      const start = -math.pi / 2;
      canvas.drawArc(
        Rect.fromCircle(center: center, radius: radius),
        start,
        2 * math.pi * v,
        false,
        arc,
      );
    }
  }

  @override
  bool shouldRepaint(_RingPainter old) => old.value != value || old.color != color;
}
