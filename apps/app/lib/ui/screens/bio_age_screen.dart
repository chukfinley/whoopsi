import 'package:flutter/material.dart';
import '../../models/night.dart';
import '../../theme/gh_theme.dart';
import '../../widgets/gh/gh_common.dart';

/// Google-Health "Biologisches Alter" detail screen (dark).
///
/// Estimated biological age from HRV · RHR · Schlaf (no blood markers in our
/// data), with per-biomarker contributions. Shows "Keine Daten" when there is
/// no history to estimate from.
class BioAgeScreen extends StatelessWidget {
  final Night night;
  final VoidCallback onBack;
  final List<Night> history;
  final VoidCallback? onPrevDay;
  final VoidCallback? onNextDay;
  final bool isLatest;

  const BioAgeScreen({
    super.key,
    required this.night,
    required this.onBack,
    required this.history,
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
    // We have no birthdate in the data, so we never fabricate an absolute
    // chronological/biological age. Instead we report how today's biomarkers
    // compare to the user's own baseline — expressed as a relative "Alters-
    // tendenz" in years younger/older than their personal norm.
    final hrvA = _allAvg((n) => n.sdnn);
    final rhrA = _allAvg((n) => n.rhr);
    final slpA = _allAvg((n) => n.sleep);
    final hasData = hrvA != null && rhrA != null;

    final sdnn = night.sdnn ?? hrvA ?? 0;
    final rhr = night.rhr ?? rhrA ?? 0;
    final slp = night.sleep ?? slpA ?? 0;

    final dHrv = -((sdnn - (hrvA ?? sdnn)) / ((hrvA ?? 1) == 0 ? 1 : (hrvA ?? 1)) * 6);
    final dRhr = ((rhr - (rhrA ?? rhr)) / ((rhrA ?? 1) == 0 ? 1 : (rhrA ?? 1)) * 8);
    final dSlp = -((slp - (slpA ?? slp)) / 100 * 4);
    // Net deviation in "years" relative to the user's own baseline.
    final diff = dHrv + dRhr + dSlp;
    final heroValue = diff <= -0.2
        ? '−${diff.abs().toStringAsFixed(1)} J.'
        : diff >= 0.2
            ? '+${diff.toStringAsFixed(1)} J.'
            : '±0 J.';
    final dword = diff <= -0.2
        ? '${diff.abs().toStringAsFixed(1)} Jahre jünger als deine Baseline'
        : diff >= 0.2
            ? '${diff.toStringAsFixed(1)} Jahre älter als deine Baseline'
            : 'auf Höhe deiner Baseline';

    return GHDetailScaffold(
      title: 'Alterstendenz',
      onBack: onBack,
      appBarActions: const [Icon(Icons.more_vert, color: GHt.text), SizedBox(width: 8)],
      dayLabel: ghDayLabel(night, isLatest),
      onPrevDay: onPrevDay,
      onNextDay: onNextDay,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          GHHeroValue(
            value: hasData ? heroValue : 'Keine Daten',
            dim: !hasData,
            icon: Icons.eco,
            iconColor: GHt.green,
            caption: hasData
                ? dword
                : 'Noch nicht genug Nächte für eine Schätzung',
          ),
          if (hasData) ...[
            GHSection(
              title: 'Alters-Biomarker',
              child: Column(
                children: [
                  _bm('Schlaf', dSlp, Icons.nightlight_round, GHt.lilac),
                  const SizedBox(height: 10),
                  _bm('Aktivität', dRhr, Icons.directions_run, GHt.orange),
                  const SizedBox(height: 10),
                  _bm('Fitness', dHrv, Icons.show_chart, GHt.teal),
                ],
              ),
            ),
          ],
          const GHNote(
            text: 'Relative Tendenz aus HRV · Ruhepuls · Schlaf gegenüber deiner eigenen '
                'Baseline. Kein absolutes biologisches Alter, da uns dein Geburtsdatum '
                'nicht vorliegt (auch keine Blutwerte in unseren Daten).',
          ),
        ],
      ),
    );
  }

  Widget _bm(String name, double delta, IconData icon, Color color) {
    final w = delta <= -0.2
        ? '${delta.abs().toStringAsFixed(1)} J. jünger'
        : delta >= 0.2
            ? '${delta.toStringAsFixed(1)} J. älter'
            : 'auf Höhe';
    final c = delta <= -0.2 ? GHt.green : delta >= 0.2 ? GHt.yellow : GHt.textDim;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
      decoration: BoxDecoration(
        color: GHt.tile,
        borderRadius: BorderRadius.circular(GHt.rTile),
      ),
      child: Row(
        children: [
          Container(
            width: 38,
            height: 38,
            decoration: BoxDecoration(
              color: color.withValues(alpha: 0.16),
              borderRadius: BorderRadius.circular(10),
            ),
            child: Icon(icon, size: 20, color: color),
          ),
          const SizedBox(width: 14),
          Expanded(
            child: Text(name, style: const TextStyle(fontSize: 14, color: GHt.text)),
          ),
          Text(w, style: TextStyle(fontSize: 13.5, fontWeight: FontWeight.w600, color: c)),
        ],
      ),
    );
  }
}
