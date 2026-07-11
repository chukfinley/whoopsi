import 'package:flutter/material.dart';
import '../../models/night.dart';
import '../../theme/gh_theme.dart';
import '../../widgets/gh/gh_common.dart';

/// Google-Health "Energie" detail screen (dark).
///
/// Big energy-bank percentage (or "Keine Daten"), charged/drained stats, a
/// coaching paragraph, and a 14-night energy-bank trend.
class EnergyScreen extends StatelessWidget {
  final Night night;
  final VoidCallback onBack;
  final List<Night> history;
  final VoidCallback? onPrevDay;
  final VoidCallback? onNextDay;
  final bool isLatest;

  const EnergyScreen({
    super.key,
    required this.night,
    required this.onBack,
    required this.history,
    this.onPrevDay,
    this.onNextDay,
    this.isLatest = true,
  });

  @override
  Widget build(BuildContext context) {
    final energy = night.energy;
    final hasData = energy != null;
    final e = energy ?? 0;

    final idx = history.indexWhere((n) => n.date == night.date);
    final i = idx < 0 ? history.length - 1 : idx;
    final prev = i > 0 ? history[i - 1].energy : null;
    // Real night-over-night change in the energy bank. Only meaningful when a
    // previous night actually exists — otherwise we show nothing (never a
    // fabricated charged/drained split).
    final chg = (hasData && prev != null) ? e - prev : null;
    final charged = chg != null && chg > 0 ? chg : 0.0;
    final drained = chg != null && chg < 0 ? -chg : 0.0;

    final co = !hasData
        ? 'Sobald wir eine Nacht aufgezeichnet haben, zeigen wir hier deine Energiebank.'
        : e >= 80
            ? 'Solide Erholung letzte Nacht. Deine Energiebank ist hoch — ein guter Start in '
                'den Tag. Teile sie dir gut ein.'
            : e >= 40
                ? 'Teilweise aufgeladen. Halte Aufwand und Erholung im Gleichgewicht, damit '
                    'deine Energiebank nicht absinkt.'
                : 'Niedrige Energiebank. Priorisiere Ruhe und Erholung — deine Reserven sind knapp.';

    final start = (i - 13).clamp(0, history.length);
    final slice = history.sublist(start, (i + 1).clamp(0, history.length));
    final bars = [
      for (final n in slice) GHBar(n.energy, highlight: n.date == night.date),
    ];

    return GHDetailScaffold(
      title: 'Energie',
      onBack: onBack,
      appBarActions: const [Icon(Icons.more_vert, color: GHt.text), SizedBox(width: 8)],
      dayLabel: ghDayLabel(night, isLatest),
      onPrevDay: onPrevDay,
      onNextDay: onNextDay,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          GHHeroValue(
            value: hasData ? '${e.round()}%' : 'Keine Daten',
            dim: !hasData,
            icon: Icons.battery_charging_full,
            iconColor: GHt.green,
            caption: hasData
                ? 'Energiebank'
                : 'Keine Energiedaten für diesen Zeitraum',
          ),
          if (hasData && chg != null) ...[
            const SizedBox(height: 24),
            GHStatRow(tiles: [
              GHStatTile(
                  value: '+${charged.round()}%',
                  label: 'Aufgeladen',
                  valueColor: GHt.green),
              GHStatTile(
                  value: '-${drained.round()}%',
                  label: 'Verbraucht',
                  valueColor: GHt.red),
            ]),
          ],
          GHSection(title: 'Coaching', body: co),
          if (slice.where((n) => n.energy != null).isNotEmpty)
            GHSection(
              title: 'Energiebank, letzte 14 Nächte',
              child: GHMiniBars(
                bars: bars,
                min: 0,
                max: 100,
                accent: GHt.green,
                leftCap: slice.isNotEmpty ? slice.first.date : '',
                rightCap: slice.isNotEmpty ? slice.last.date : '',
              ),
            ),
        ],
      ),
    );
  }
}
