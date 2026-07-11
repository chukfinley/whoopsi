import 'package:flutter/material.dart';
import '../../models/night.dart';
import '../../theme/gh_theme.dart';
import '../../widgets/gh/gh_common.dart';

/// Google-Health "Tagesform-Index" (recovery) detail screen (dark).
///
/// Mirrors signal_005: app bar + period tabs + day-nav, a big value
/// ("Wird kalibriert" when null), then explanation sections. Shows the real
/// recovery score and the HRV/RHR that drive it, plus a 14-night trend.
class RecoveryScreen extends StatelessWidget {
  final Night night;
  final VoidCallback onBack;
  final List<Night> history;
  final void Function()? onOpenSleep;
  final VoidCallback? onPrevDay;
  final VoidCallback? onNextDay;
  final bool isLatest;

  const RecoveryScreen({
    super.key,
    required this.night,
    required this.onBack,
    required this.history,
    this.onOpenSleep,
    this.onPrevDay,
    this.onNextDay,
    this.isLatest = true,
  });

  double? _allAvg(double? Function(Night) get) {
    final a = <double>[];
    for (final n in history) {
      final v = get(n);
      if (v != null) a.add(v);
    }
    if (a.isEmpty) return null;
    return a.reduce((x, y) => x + y) / a.length;
  }

  @override
  Widget build(BuildContext context) {
    final rec = night.recovery;
    final hasData = rec != null;
    final hrvA = _allAvg((n) => n.sdnn);
    final aboveAvg = night.sdnn != null && hrvA != null && night.sdnn! >= hrvA;
    final col = GHt.recoveryColor(rec);

    final body = !hasData
        ? 'Trage dein Gerät beim Schlafen, um deinen ersten Tagesform-Index zu '
            'berechnen. Wir analysieren die wichtigsten Faktoren der Regeneration.'
        : 'Deine Tagesform ist ${rec >= 66 ? 'stark' : rec >= 34 ? 'durchschnittlich' : 'niedrig'} heute. '
            'Deine Ruhe-HRV (${_fmt(night.sdnn, 1)} ms) liegt ${aboveAvg ? 'nahe oder über' : 'unter'} '
            'ihrem Durchschnitt von ${_fmt(hrvA, 1)} ms.';

    return GHDetailScaffold(
      title: 'Tagesform-Index',
      onBack: onBack,
      appBarActions: const [Icon(Icons.more_vert, color: GHt.text), SizedBox(width: 8)],
      dayLabel: ghDayLabel(night, isLatest),
      onPrevDay: onPrevDay,
      onNextDay: onNextDay,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          GHHeroValue(
            value: hasData ? '${rec.round()}%' : 'Wird kalibriert',
            dim: !hasData,
            icon: Icons.favorite,
            iconColor: col,
            caption: hasData
                ? (rec >= 66 ? 'Gut erholt' : rec >= 34 ? 'Mäßig erholt' : 'Wenig erholt')
                : null,
          ),
          if (hasData) ...[
            const SizedBox(height: 24),
            GHStatRow(tiles: [
              GHStatTile(value: '${_fmt(night.sdnn, 1)} ms', label: 'Ruhe-HRV'),
              GHStatTile(value: '${_fmt(night.rhr, 0)} bpm', label: 'Ruhepuls'),
            ]),
          ],
          GHSection(title: 'Das hat deine Tagesform beeinflusst', body: body),
          if (onOpenSleep != null)
            GHSection(
              title: 'Schlaf',
              child: Material(
                color: GHt.tile,
                borderRadius: BorderRadius.circular(GHt.rTile),
                child: InkWell(
                  borderRadius: BorderRadius.circular(GHt.rTile),
                  onTap: onOpenSleep,
                  child: Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 16),
                    child: Row(
                      children: [
                        const Icon(Icons.nightlight_round, color: GHt.lilac, size: 22),
                        const SizedBox(width: 14),
                        const Expanded(
                          child: Text('Schlaf der letzten Nacht ansehen',
                              style: TextStyle(fontSize: 14, color: GHt.text)),
                        ),
                        Text(night.sleep == null ? '' : '${night.sleep!.round()}%',
                            style: const TextStyle(
                                fontSize: 14, fontWeight: FontWeight.w600, color: GHt.textDim)),
                        const SizedBox(width: 6),
                        const Icon(Icons.chevron_right, color: GHt.textFaint, size: 20),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          GHSection(
            title: 'Über die Tagesform',
            body: 'Der Tagesform-Index gibt an, wie gut sich dein Körper von Training, '
                'Stress oder Krankheit erholt hat. Er wird aus HRV, Ruhepuls und Schlaf '
                'berechnet.',
          ),
        ],
      ),
    );
  }
}

String _fmt(num? v, int d) => v == null ? '—' : v.toDouble().toStringAsFixed(d);
