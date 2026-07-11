import 'package:flutter/material.dart';
import '../../models/night.dart';
import '../../theme/gh_theme.dart';
import '../../widgets/gh/gh_common.dart';
import '../../widgets/gh/gh_hypnogram.dart';
import '../theme/bevel_theme.dart' show fmtClock;

/// Google-Health "Schlaf" detail screen (dark).
///
/// Matches signal_002: "Schlaf" app bar (back, +, ⋮), the T/W/M/3M/J period
/// tabs, a "Heute" + ‹ › day-nav row, then a big duration value with a moon
/// icon on the right. When the night has stage segments it renders the
/// hypnogram + per-stage legend below; otherwise the "Keine Daten" empty state.
class GHSleepScreen extends StatelessWidget {
  final Night night;
  final VoidCallback onBack;
  final VoidCallback? onPrevDay;
  final VoidCallback? onNextDay;
  final bool isLatest;

  const GHSleepScreen({
    super.key,
    required this.night,
    required this.onBack,
    this.onPrevDay,
    this.onNextDay,
    this.isLatest = true,
  });

  static String _dayLabel(Night n, bool isLatest) {
    if (isLatest) return 'Heute';
    final p = n.date.split('-');
    if (p.length != 3) return n.date;
    return '${p[2]}.${p[1]}.${p[0]}';
  }

  static String _durationLabel(double mins) {
    final t = mins.round();
    return '${t ~/ 60} Std. ${t % 60} Min.';
  }

  @override
  Widget build(BuildContext context) {
    final asleep = night.mins.asleep;
    final hasData = night.segments.isNotEmpty && asleep > 0;

    return GHDetailScaffold(
      title: 'Schlaf',
      onBack: onBack,
      appBarActions: const [
        Icon(Icons.add, color: GHt.text),
        SizedBox(width: 8),
        Icon(Icons.more_vert, color: GHt.text),
        SizedBox(width: 4),
      ],
      dayLabel: _dayLabel(night, isLatest),
      onPrevDay: onPrevDay,
      onNextDay: onNextDay,
      child: hasData ? _withData(context, asleep) : _emptyState(),
    );
  }

  Widget _moon() {
    return Container(
      width: 64,
      height: 64,
      decoration: const BoxDecoration(
        color: Color(0xFF2A2342),
        shape: BoxShape.circle,
      ),
      child: const Icon(Icons.nightlight_round, color: GHt.lilac, size: 30),
    );
  }

  Widget _emptyState() {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        const Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                'Keine Daten',
                style: TextStyle(
                  fontSize: 44,
                  fontWeight: FontWeight.w400,
                  color: GHt.text,
                  height: 1.0,
                ),
              ),
              SizedBox(height: 10),
              Text(
                'Keine Schlafdaten für diesen Zeitraum',
                style: TextStyle(fontSize: 15, color: GHt.textDim),
              ),
            ],
          ),
        ),
        const SizedBox(width: 12),
        _moon(),
      ],
    );
  }

  Widget _withData(BuildContext context, double asleep) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    _durationLabel(asleep),
                    style: const TextStyle(
                      fontSize: 40,
                      fontWeight: FontWeight.w400,
                      color: GHt.text,
                      height: 1.0,
                    ),
                  ),
                  const SizedBox(height: 10),
                  Text(
                    '${fmtClock(night.segments.first.startMs)} – ${fmtClock(night.segments.last.endMs)}',
                    style: const TextStyle(fontSize: 15, color: GHt.textDim),
                  ),
                ],
              ),
            ),
            const SizedBox(width: 12),
            _moon(),
          ],
        ),
        const SizedBox(height: 32),
        const Text(
          'Schlafphasen',
          style: TextStyle(
            fontSize: 16,
            fontWeight: FontWeight.w600,
            color: GHt.text,
          ),
        ),
        const SizedBox(height: 18),
        GHHypnogram(night: night),
      ],
    );
  }
}
