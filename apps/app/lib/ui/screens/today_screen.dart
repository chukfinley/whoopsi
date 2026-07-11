import 'package:flutter/material.dart';

import '../../models/night.dart';
import '../../theme/gh_theme.dart';
import '../../widgets/gh/bento_card.dart';
import '../../widgets/gh/gh_score_ring.dart';

/// Root of the redesigned Google-Health UI: a two-tab shell with a bottom nav
/// ("Heute" + "Gesundheit"). Kept as `TodayScreen` so the router wiring is
/// unchanged — it simply hosts both tabs.
///
/// Renders the real [Night] data; shows "Keine Daten" / calibrating states the
/// way Google Health does when a value is null.
class TodayScreen extends StatefulWidget {
  final Night night;
  final List<Night> history; // chronological, [night] is the latest shown
  final void Function(String screen) onOpen; // 'sleep' | 'recovery' | ...
  final VoidCallback? onPrevDay;
  final VoidCallback? onNextDay;

  const TodayScreen({
    super.key,
    required this.night,
    required this.history,
    required this.onOpen,
    this.onPrevDay,
    this.onNextDay,
  });

  @override
  State<TodayScreen> createState() => _TodayScreenState();
}

class _TodayScreenState extends State<TodayScreen> {
  int _tab = 1; // 0 = Heute, 1 = Gesundheit (mirror GH default landing)

  /// Weekday index (0..6) the GH cards highlight, mapped onto the S S M D M D F
  /// header (index 0 = Sun, 6 = Sat → DateTime weekday 7→0, 1→2 … 6→6 with the
  /// duplicated-S layout the app uses). We map Mon..Sun → fixed slots.
  int get _activeWeekday {
    final p = widget.night.date.split('-');
    if (p.length != 3) return 6;
    final y = int.tryParse(p[0]), mo = int.tryParse(p[1]), d = int.tryParse(p[2]);
    if (y == null || mo == null || d == null) return 6;
    // DateTime.weekday: Mon=1..Sun=7. GH header: S S M D M D F.
    // slot layout: 0=Sun,1=Sat(extra S?),2=Mon,3=Tue,4=Mit,5=Don,6=Fre.
    // Simpler faithful map: Mon→2, Tue→3, Wed→4, Thu→5, Fri→6, Sat→1, Sun→0.
    const map = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 1, 7: 0};
    return map[DateTime(y, mo, d).weekday] ?? 6;
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: GHt.bg,
      body: SafeArea(
        bottom: false,
        child: _tab == 0
            ? _HeuteTab(
                night: widget.night,
                weekday: _activeWeekday,
                onOpen: widget.onOpen,
              )
            : _GesundheitTab(
                night: widget.night,
                weekday: _activeWeekday,
                onOpen: widget.onOpen,
              ),
      ),
      bottomNavigationBar: _BottomNav(
        index: _tab,
        onTap: (i) => setState(() => _tab = i),
      ),
    );
  }
}

// ───────────────────────────── shared helpers ─────────────────────────────

String _sleepValue(Night n) {
  final a = n.mins.asleep;
  if (a <= 0) return 'Keine Daten';
  final t = a.round();
  return '${t ~/ 60} Std. ${t % 60} Min.';
}

String _intVal(double? v, String unit) =>
    v == null ? 'Keine Daten' : '${v.round()} $unit';

String _bandOf(double? s) =>
    s == null ? 'low' : (s < 34 ? 'low' : (s < 67 ? 'medium' : 'high'));

String _stressBandLabel(String band) =>
    band == 'high' ? 'Hoch' : (band == 'medium' ? 'Mittel' : 'Niedrig');

// ───────────────────────────────── Heute ──────────────────────────────────

class _HeuteTab extends StatefulWidget {
  final Night night;
  final int weekday;
  final void Function(String) onOpen;
  const _HeuteTab({required this.night, required this.weekday, required this.onOpen});

  @override
  State<_HeuteTab> createState() => _HeuteTabState();
}

class _HeuteTabState extends State<_HeuteTab> {
  bool _showOnboarding = true;

  @override
  Widget build(BuildContext context) {
    final night = widget.night;
    final onOpen = widget.onOpen;
    final rec = night.recovery;
    final ringValue = rec == null ? null : (rec / 100).clamp(0.0, 1.0);

    return ListView(
      padding: const EdgeInsets.fromLTRB(GHt.gutter, 0, GHt.gutter, 24),
      children: [
        const _TopBar(title: 'Google Health'),
        const SizedBox(height: 12),
        // Hero ring (left) + small metric cards (right)
        IntrinsicHeight(
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              GHScoreRing(
                value: ringValue,
                centerValue: rec == null ? '—' : '${rec.round()}%',
                caption: rec == null ? 'Wird kalibriert' : 'Tagesform',
                title: 'Tagesform-\nIndex',
                color: GHt.blue,
                size: 150,
                onTap: () => onOpen('recovery'),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Column(
                  children: [
                    _MiniCard(
                      icon: Icons.directions_walk,
                      iconColor: GHt.teal,
                      label: 'Ruhepuls',
                      value: _intVal(night.rhr, 'bpm'),
                      onTap: () => onOpen('rhr'),
                    ),
                    const SizedBox(height: 10),
                    _MiniCard(
                      icon: Icons.favorite,
                      iconColor: GHt.blue,
                      label: 'HRV',
                      value: _intVal(night.sdnn, 'ms'),
                      onTap: () => onOpen('sdnn'),
                    ),
                    const SizedBox(height: 10),
                    _MiniCard(
                      icon: Icons.nightlight_round,
                      iconColor: GHt.lilac,
                      label: 'Schlafdauer',
                      value: night.mins.asleep <= 0 ? 'Keine Daten' : _sleepValue(night),
                      onTap: () => onOpen('sleep'),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
        const SizedBox(height: 16),
        // Action pills
        Row(
          children: [
            Expanded(
              child: _ActionPill(
                icon: Icons.add,
                label: 'Eintragen',
                onTap: () => onOpen('strain'),
              ),
            ),
            const SizedBox(width: 12),
            Expanded(
              child: _ActionPill(
                icon: Icons.directions_run,
                label: 'Starten',
                onTap: () => onOpen('strain'),
              ),
            ),
            const SizedBox(width: 12),
            _SquarePill(icon: Icons.edit, onTap: () => onOpen('recovery')),
          ],
        ),
        if (_showOnboarding) ...[
          const SizedBox(height: 16),
          _OnboardingCard(
            onOpen: onOpen,
            onClose: () => setState(() => _showOnboarding = false),
          ),
        ],
      ],
    );
  }
}

class _MiniCard extends StatelessWidget {
  final IconData icon;
  final Color iconColor;
  final String label;
  final String value;
  final VoidCallback onTap;
  const _MiniCard({
    required this.icon,
    required this.iconColor,
    required this.label,
    required this.value,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return Material(
      color: GHt.tile,
      borderRadius: BorderRadius.circular(16),
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(16),
        child: Padding(
          padding: const EdgeInsets.fromLTRB(12, 10, 12, 10),
          child: Row(
            children: [
              Icon(icon, size: 18, color: iconColor),
              const SizedBox(width: 10),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(label,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(fontSize: 12.5, color: GHt.text)),
                    const SizedBox(height: 2),
                    Text(value,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(fontSize: 12, color: GHt.textDim)),
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _ActionPill extends StatelessWidget {
  final IconData icon;
  final String label;
  final VoidCallback onTap;
  const _ActionPill({required this.icon, required this.label, required this.onTap});

  @override
  Widget build(BuildContext context) {
    return Material(
      color: GHt.tile2,
      borderRadius: BorderRadius.circular(22),
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(22),
        child: Padding(
          padding: const EdgeInsets.symmetric(vertical: 13),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Icon(icon, size: 18, color: GHt.text),
              const SizedBox(width: 8),
              Text(label,
                  style: const TextStyle(
                      fontSize: 14, fontWeight: FontWeight.w500, color: GHt.text)),
            ],
          ),
        ),
      ),
    );
  }
}

class _SquarePill extends StatelessWidget {
  final IconData icon;
  final VoidCallback onTap;
  const _SquarePill({required this.icon, required this.onTap});

  @override
  Widget build(BuildContext context) {
    return Material(
      color: GHt.tile2,
      borderRadius: BorderRadius.circular(16),
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(16),
        child: SizedBox(
          width: 48,
          height: 48,
          child: Icon(icon, size: 18, color: GHt.text),
        ),
      ),
    );
  }
}

class _OnboardingCard extends StatelessWidget {
  final void Function(String) onOpen;
  final VoidCallback onClose;
  const _OnboardingCard({required this.onOpen, required this.onClose});

  @override
  Widget build(BuildContext context) {
    Widget row(IconData icon, Color c, String text) => Padding(
          padding: const EdgeInsets.symmetric(vertical: 10),
          child: Row(
            children: [
              Container(
                width: 40,
                height: 40,
                decoration: BoxDecoration(
                  color: c.withValues(alpha: 0.18),
                  borderRadius: BorderRadius.circular(10),
                ),
                child: Icon(icon, size: 20, color: c),
              ),
              const SizedBox(width: 14),
              Expanded(
                child: Text(text,
                    style: const TextStyle(fontSize: 14, color: GHt.text)),
              ),
              const Icon(Icons.radio_button_unchecked,
                  size: 20, color: GHt.textFaint),
            ],
          ),
        );

    return Container(
      padding: const EdgeInsets.fromLTRB(16, 16, 16, 8),
      decoration: BoxDecoration(
        color: GHt.tile,
        borderRadius: BorderRadius.circular(GHt.rTile),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Container(
                width: 36,
                height: 36,
                alignment: Alignment.center,
                decoration: const BoxDecoration(
                  color: GHt.tile2,
                  shape: BoxShape.circle,
                ),
                child: const Text('0/3',
                    style: TextStyle(
                        fontSize: 11, fontWeight: FontWeight.w600, color: GHt.text)),
              ),
              const SizedBox(width: 14),
              const Expanded(
                child: Text('Willkommen! Beginnen wir mit der Einrichtung.',
                    style: TextStyle(
                        fontSize: 15, fontWeight: FontWeight.w500, color: GHt.text)),
              ),
            ],
          ),
          const SizedBox(height: 8),
          const Divider(color: GHt.tile2, height: 1),
          row(Icons.medical_services_outlined, GHt.blue,
              'Medizinische Daten verknüpfen'),
          row(Icons.directions_walk, GHt.teal,
              'Mit dem Smartphone Schritte aufzeichnen'),
          row(Icons.group_outlined, GHt.orange,
              'Für mehr Motivation Freunde hinzufügen'),
          const SizedBox(height: 8),
          SizedBox(
            width: double.infinity,
            child: Material(
              color: GHt.blue,
              borderRadius: BorderRadius.circular(22),
              child: InkWell(
                onTap: onClose,
                borderRadius: BorderRadius.circular(22),
                child: const Padding(
                  padding: EdgeInsets.symmetric(vertical: 13),
                  child: Center(
                    child: Text('Schließen',
                        style: TextStyle(
                            fontSize: 14,
                            fontWeight: FontWeight.w600,
                            color: Color(0xFF06243F))),
                  ),
                ),
              ),
            ),
          ),
          const SizedBox(height: 8),
        ],
      ),
    );
  }
}

// ──────────────────────────────── Gesundheit ──────────────────────────────

class _GesundheitTab extends StatelessWidget {
  final Night night;
  final int weekday;
  final void Function(String) onOpen;
  const _GesundheitTab({required this.night, required this.weekday, required this.onOpen});

  @override
  Widget build(BuildContext context) {
    final n = night;

    final cards = <Widget>[
      // Schlafdauer
      BentoCard(
        title: 'Schlafdauer',
        value: _sleepValue(n),
        empty: n.mins.asleep <= 0,
        accent: GHt.lilac,
        activeWeekday: weekday,
        dottedWeekday: n.mins.asleep <= 0,
        pill: n.mins.asleep <= 0 ? 'Keine Daten' : null,
        onTap: () => onOpen('sleep'),
      ),
      // Tagesform-Index (recovery)
      BentoCard(
        title: 'Tagesform-Index',
        value: n.recovery == null ? 'Wird kalibriert' : '${n.recovery!.round()}%',
        empty: n.recovery == null,
        accent: GHt.green,
        activeWeekday: weekday,
        dottedWeekday: n.recovery == null,
        pill: n.recovery == null ? 'Wird kalibriert' : null,
        onTap: () => onOpen('recovery'),
      ),
      // Ruhepuls
      BentoCard(
        title: 'Ruhepuls',
        value: _intVal(n.rhr, 'bpm'),
        empty: n.rhr == null,
        accent: GHt.red,
        activeWeekday: weekday,
        dottedWeekday: n.rhr == null,
        pill: n.rhr == null ? 'Keine Daten' : null,
        onTap: () => onOpen('rhr'),
      ),
      // HRV
      BentoCard(
        title: 'HRV',
        value: _intVal(n.sdnn, 'ms'),
        empty: n.sdnn == null,
        accent: GHt.teal,
        activeWeekday: weekday,
        dottedWeekday: n.sdnn == null,
        pill: n.sdnn == null ? 'Keine Daten' : null,
        onTap: () => onOpen('sdnn'),
      ),
      // Belastung (strain)
      BentoCard(
        title: 'Belastung',
        value: n.strain == null ? 'Keine Daten' : n.strain!.toStringAsFixed(1),
        empty: n.strain == null,
        accent: GHt.orange,
        activeWeekday: weekday,
        dottedWeekday: n.strain == null,
        pill: n.strain == null
            ? 'Keine Daten'
            : (n.strain! >= 14 ? 'Hoch' : 'Im Ziel'),
        onTap: () => onOpen('strain'),
      ),
      // Energie (energy bank)
      BentoCard(
        title: 'Energie',
        value: n.energy == null ? 'Keine Daten' : '${n.energy!.round()}%',
        empty: n.energy == null,
        accent: GHt.yellow,
        activeWeekday: weekday,
        dottedWeekday: n.energy == null,
        pill: n.energy == null ? 'Keine Daten' : null,
        onTap: () => onOpen('energy'),
      ),
      // Stress
      BentoCard(
        title: 'Stress',
        value: n.stress == null
            ? 'Keine Daten'
            : (n.stress! / 100 * 3).toStringAsFixed(1).replaceAll('.', ','),
        empty: n.stress == null,
        accent: GHt.purple,
        activeWeekday: weekday,
        dottedWeekday: n.stress == null,
        pill: n.stress == null
            ? 'Keine Daten'
            : _stressBandLabel(n.stressBand ?? _bandOf(n.stress)),
        onTap: () => onOpen('stress'),
      ),
      // SpO2
      BentoCard(
        title: 'SpO₂',
        value: _intVal(n.spo2, '%'),
        empty: n.spo2 == null,
        accent: GHt.blue,
        activeWeekday: weekday,
        dottedWeekday: n.spo2 == null,
        pill: n.spo2 == null ? 'Keine Daten' : null,
        onTap: () => onOpen('spo2'),
      ),
      // Hauttemperatur
      BentoCard(
        title: 'Hauttemperatur',
        value: n.temp == null ? 'Keine Daten' : '${n.temp!.toStringAsFixed(1)} °C',
        empty: n.temp == null,
        accent: GHt.yellow,
        activeWeekday: weekday,
        dottedWeekday: n.temp == null,
        pill: n.temp == null ? 'Keine Daten' : null,
        onTap: () => onOpen('temp'),
      ),
      // Alterstendenz (relative to the user's own baseline — no fabricated age)
      BentoCard(
        title: 'Alterstendenz',
        value: (n.sdnn == null || n.rhr == null) ? 'Keine Daten' : 'Tendenz',
        empty: n.sdnn == null || n.rhr == null,
        accent: GHt.green,
        activeWeekday: weekday,
        dottedWeekday: n.sdnn == null || n.rhr == null,
        pill: (n.sdnn == null || n.rhr == null) ? 'Keine Daten' : 'ansehen',
        onTap: () => onOpen('bio'),
      ),
      // Schritte — Whoop accel is too low-rate to count steps → no data,
      // exactly like Google Health shows for missing data. No detail screen
      // exists for steps, so the card is intentionally inert (no dead tap to an
      // unrelated screen).
      BentoCard(
        title: 'Schritte',
        value: 'Keine Daten',
        empty: true,
        accent: GHt.blue,
        activeWeekday: weekday,
        dottedWeekday: true,
        pill: 'Keine Daten',
      ),
      // Trainingstage / Aktivität — no activity tracking from the sleep strap.
      // Inert for the same reason (no real destination).
      BentoCard(
        title: 'Trainingstage',
        value: 'Keine Daten',
        empty: true,
        accent: GHt.teal,
        activeWeekday: weekday,
        dottedWeekday: true,
        pill: 'Keine Daten',
      ),
    ];

    return CustomScrollView(
      slivers: [
        const SliverToBoxAdapter(child: _TopBar(title: 'Google Health', centered: true)),
        SliverPadding(
          padding: const EdgeInsets.fromLTRB(GHt.gutter, 12, GHt.gutter, 24),
          sliver: SliverGrid(
            gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
              crossAxisCount: 2,
              mainAxisSpacing: 12,
              crossAxisSpacing: 12,
              mainAxisExtent: 184,
            ),
            delegate: SliverChildListDelegate(cards),
          ),
        ),
      ],
    );
  }
}

// ───────────────────────────────── chrome ─────────────────────────────────

/// Centered "Google Health" top bar: device icon left, avatar right.
class _TopBar extends StatelessWidget {
  final String title;
  final bool centered;
  const _TopBar({required this.title, this.centered = true});

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(2, 8, 2, 0),
      child: SizedBox(
        height: 52,
        child: Stack(
          children: [
            const Align(
              alignment: Alignment.centerLeft,
              child: Icon(Icons.devices_other, size: 24, color: GHt.text),
            ),
            Align(
              alignment: Alignment.center,
              child: Text(
                title,
                style: const TextStyle(
                  fontSize: 19,
                  fontWeight: FontWeight.w500,
                  color: GHt.text,
                ),
              ),
            ),
            Align(
              alignment: Alignment.centerRight,
              child: Container(
                width: 34,
                height: 34,
                alignment: Alignment.center,
                decoration: const BoxDecoration(
                  color: GHt.tile2,
                  shape: BoxShape.circle,
                ),
                child: const Text('C',
                    style: TextStyle(
                        fontSize: 14, fontWeight: FontWeight.w600, color: GHt.text)),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _BottomNav extends StatelessWidget {
  final int index;
  final ValueChanged<int> onTap;
  const _BottomNav({required this.index, required this.onTap});

  @override
  Widget build(BuildContext context) {
    Widget item(int i, IconData icon, String label) {
      final active = i == index;
      return Expanded(
        child: InkWell(
          onTap: () => onTap(i),
          child: Padding(
            padding: const EdgeInsets.symmetric(vertical: 8),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Container(
                  padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 4),
                  decoration: active
                      ? BoxDecoration(
                          color: GHt.blue.withValues(alpha: 0.22),
                          borderRadius: BorderRadius.circular(16),
                        )
                      : null,
                  child: Icon(icon,
                      size: 22, color: active ? GHt.blue : GHt.textDim),
                ),
                const SizedBox(height: 4),
                Text(label,
                    style: TextStyle(
                        fontSize: 12,
                        fontWeight: active ? FontWeight.w600 : FontWeight.w400,
                        color: active ? GHt.blue : GHt.textDim)),
              ],
            ),
          ),
        ),
      );
    }

    return Container(
      decoration: const BoxDecoration(
        color: GHt.bg,
        border: Border(top: BorderSide(color: GHt.tile, width: 1)),
      ),
      child: SafeArea(
        top: false,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 12),
          child: Row(
            children: [
              item(0, Icons.wb_twilight, 'Heute'),
              item(1, Icons.favorite, 'Gesundheit'),
            ],
          ),
        ),
      ),
    );
  }
}
