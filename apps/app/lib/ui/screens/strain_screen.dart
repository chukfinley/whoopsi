import 'package:flutter/material.dart';
import '../../models/night.dart';
import '../../theme/gh_theme.dart';
import '../../widgets/gh/gh_common.dart';

/// Google-Health "Belastung" (strain) detail screen (dark).
///
/// Big strain value (0–21) or "Keine Daten", an estimated-energy stat, a
/// coaching paragraph and a 14-night trend. Daytime HR zones aren't captured by
/// the sleep-only strap DB, so that is surfaced honestly as an empty state.
class StrainScreen extends StatelessWidget {
  final Night night;
  final VoidCallback onBack;
  final List<Night> history;
  final VoidCallback? onPrevDay;
  final VoidCallback? onNextDay;
  final bool isLatest;

  const StrainScreen({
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
    final strain = night.strain;
    final hasData = strain != null;
    final rec = night.recovery ?? 0;
    final tgt = rec >= 66 ? '14–18' : rec >= 34 ? '10–14' : '6–10';
    final col = GHt.strainColor(strain);

    final co = !hasData
        ? 'Trage dein Gerät tagsüber, um deine Belastung zu erfassen.'
        : (strain >= 14
            ? 'Du hast dein Belastungsziel erreicht. Konzentriere dich jetzt darauf, '
                'langsam herunterzufahren und zu regenerieren.'
            : rec >= 34
                ? 'Dein Körper ist heute zu moderatem Training fähig. Ziel: $tgt Belastung.'
                : 'Deine Tagesform ist niedrig — halte es locker. Ziel: nur $tgt Belastung heute.');

    final idx = history.indexWhere((n) => n.date == night.date);
    final end = idx < 0 ? history.length : idx + 1;
    final start = (end - 21).clamp(0, history.length);
    final slice = history.sublist(start, end);
    final bars = [
      for (final n in slice)
        GHBar(n.strain, highlight: n.date == night.date),
    ];

    return GHDetailScaffold(
      title: 'Belastung',
      onBack: onBack,
      appBarActions: const [
        Icon(Icons.add, color: GHt.text),
        SizedBox(width: 8),
        Icon(Icons.more_vert, color: GHt.text),
        SizedBox(width: 4),
      ],
      dayLabel: ghDayLabel(night, isLatest),
      onPrevDay: onPrevDay,
      onNextDay: onNextDay,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          GHHeroValue(
            value: hasData ? strain.toStringAsFixed(1) : 'Keine Daten',
            dim: !hasData,
            icon: Icons.local_fire_department,
            iconColor: col,
            caption: hasData
                ? '${strain >= 14 ? 'Hohe Belastung' : 'Im Zielbereich'} · von 21'
                : 'Keine Belastungsdaten für diesen Zeitraum',
          ),
          if (hasData) ...[
            const SizedBox(height: 24),
            GHStatRow(tiles: [
              GHStatTile(
                  value: '${(strain * 118).round()} kcal', label: 'Geschätzte Energie'),
              GHStatTile(value: tgt, label: 'Heutiges Ziel'),
            ]),
          ],
          GHSection(title: 'Coaching', body: co),
          if (slice.where((n) => n.strain != null).isNotEmpty)
            GHSection(
              title: 'Letzte Wochen',
              child: GHMiniBars(
                bars: bars,
                min: 0,
                max: 21,
                accent: GHt.orange,
                leftCap: slice.isNotEmpty ? slice.first.date : '',
                rightCap: slice.isNotEmpty ? slice.last.date : '',
                centerCap: 'Belastung 0–21',
              ),
            ),
          const GHNote(
            text: 'Herzfrequenz-Zonen sind 0 — die tägliche HR wird vom schlaf-fokussierten '
                'Strap nicht durchgehend erfasst.',
          ),
        ],
      ),
    );
  }
}
