import 'package:flutter/material.dart';
import '../../models/night.dart';
import '../../theme/gh_theme.dart';

/// The GH day-nav label: "Heute" for the latest night, else "DD.MM.YYYY".
String ghDayLabel(Night n, bool isLatest) {
  if (isLatest) return 'Heute';
  final p = n.date.split('-');
  if (p.length != 3) return n.date;
  return '${p[2]}.${p[1]}.${p[0]}';
}

/// Period selector row: T / W / M / 3M / J pill tabs.
/// Only [selected] is functional; the rest are visual (GH parity).
class GHPeriodTabs extends StatelessWidget {
  final int selected;
  final ValueChanged<int>? onChanged;
  const GHPeriodTabs({super.key, this.selected = 0, this.onChanged});

  static const _labels = ['T', 'W', 'M', '3 M', 'J'];

  @override
  Widget build(BuildContext context) {
    return Row(
      children: List.generate(_labels.length, (i) {
        final active = i == selected;
        return Expanded(
          child: Padding(
            padding: EdgeInsets.only(right: i == _labels.length - 1 ? 0 : 8),
            child: Material(
              color: active ? GHt.blue : GHt.tile,
              borderRadius: BorderRadius.circular(GHt.rPill),
              child: InkWell(
                borderRadius: BorderRadius.circular(GHt.rPill),
                onTap: onChanged == null ? null : () => onChanged!(i),
                child: SizedBox(
                  height: 44,
                  child: Center(
                    child: Text(
                      _labels[i],
                      style: TextStyle(
                        fontSize: 14,
                        fontWeight: FontWeight.w600,
                        color: active ? const Color(0xFF06243F) : GHt.textDim,
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
      }),
    );
  }
}

/// "Heute" / date label on the left, ‹ › day-nav + calendar circles on the right.
class GHDayNav extends StatelessWidget {
  final String label; // "Heute" or a date
  final VoidCallback? onPrev; // older
  final VoidCallback? onNext; // newer (null when at latest)
  const GHDayNav({super.key, required this.label, this.onPrev, this.onNext});

  Widget _circle(IconData icon, VoidCallback? onTap, {bool faint = false}) {
    final enabled = onTap != null;
    return Padding(
      padding: const EdgeInsets.only(left: 8),
      child: Material(
        color: GHt.tile2,
        shape: const CircleBorder(),
        child: InkWell(
          customBorder: const CircleBorder(),
          onTap: onTap,
          child: SizedBox(
            width: 46,
            height: 46,
            child: Icon(
              icon,
              size: 22,
              color: (enabled && !faint) ? GHt.text : GHt.textFaint,
            ),
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Row(
      children: [
        Expanded(
          child: Text(
            label,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: const TextStyle(
              fontSize: 24,
              fontWeight: FontWeight.w400,
              color: GHt.text,
            ),
          ),
        ),
        // ‹ is "older" (onPrev), › is "newer" (onNext).
        _circle(Icons.chevron_left, onPrev),
        _circle(Icons.chevron_right, onNext, faint: onNext == null),
        _circle(Icons.calendar_today_outlined, null, faint: true),
      ],
    );
  }
}

/// Shared dark detail-screen scaffold: app bar (back + title + trailing),
/// period tabs, day-nav, then [child].
class GHDetailScaffold extends StatelessWidget {
  final String title;
  final VoidCallback onBack;
  final List<Widget> appBarActions;
  final int period;
  final ValueChanged<int>? onPeriodChanged;
  final String dayLabel;
  final VoidCallback? onPrevDay;
  final VoidCallback? onNextDay;
  final Widget child;

  const GHDetailScaffold({
    super.key,
    required this.title,
    required this.onBack,
    required this.dayLabel,
    required this.child,
    this.appBarActions = const [],
    this.period = 0,
    this.onPeriodChanged,
    this.onPrevDay,
    this.onNextDay,
  });

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: GHt.bg,
      body: SafeArea(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            // App bar
            Padding(
              padding: const EdgeInsets.fromLTRB(4, 8, 8, 4),
              child: Row(
                children: [
                  IconButton(
                    onPressed: onBack,
                    icon: const Icon(Icons.arrow_back, color: GHt.text),
                  ),
                  Expanded(
                    child: Text(
                      title,
                      style: const TextStyle(
                        fontSize: 22,
                        fontWeight: FontWeight.w500,
                        color: GHt.text,
                      ),
                    ),
                  ),
                  ...appBarActions,
                ],
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(GHt.gutter, 8, GHt.gutter, 0),
              child: GHPeriodTabs(selected: period, onChanged: onPeriodChanged),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(GHt.gutter, 22, GHt.gutter, 0),
              child: GHDayNav(
                label: dayLabel,
                onPrev: onPrevDay,
                onNext: onNextDay,
              ),
            ),
            const SizedBox(height: 24),
            Expanded(
              child: SingleChildScrollView(
                padding: const EdgeInsets.fromLTRB(GHt.gutter, 0, GHt.gutter, 40),
                child: child,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

/// The big hero value at the top of a GH detail screen: a large light-weight
/// number/label on the left, an optional caption line under it, and an optional
/// round accent icon badge on the right. Mirrors the "Keine Daten" / duration /
/// "Wird kalibriert" treatment across the Sleep / Tagesform reference screens.
class GHHeroValue extends StatelessWidget {
  final String value;
  final String? caption;
  final bool dim; // empty / calibrating → softer value color
  final IconData? icon;
  final Color iconColor;

  const GHHeroValue({
    super.key,
    required this.value,
    this.caption,
    this.dim = false,
    this.icon,
    this.iconColor = GHt.lilac,
  });

  @override
  Widget build(BuildContext context) {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                value,
                style: TextStyle(
                  fontSize: 40,
                  fontWeight: FontWeight.w400,
                  color: dim ? GHt.textDim : GHt.text,
                  height: 1.0,
                ),
              ),
              if (caption != null) ...[
                const SizedBox(height: 10),
                Text(
                  caption!,
                  style: const TextStyle(fontSize: 15, color: GHt.textDim, height: 1.4),
                ),
              ],
            ],
          ),
        ),
        if (icon != null) ...[
          const SizedBox(width: 12),
          Container(
            width: 64,
            height: 64,
            decoration: BoxDecoration(
              color: iconColor.withValues(alpha: 0.16),
              shape: BoxShape.circle,
            ),
            child: Icon(icon, color: iconColor, size: 30),
          ),
        ],
      ],
    );
  }
}

/// A section heading + optional body paragraph, GH detail-screen style
/// ("Das hat deine Tagesform beeinflusst" + explanation).
class GHSection extends StatelessWidget {
  final String title;
  final String? body;
  final Widget? trailing;
  final Widget? child;
  const GHSection({super.key, required this.title, this.body, this.trailing, this.child});

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(top: 28),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Expanded(
                child: Text(
                  title,
                  style: const TextStyle(
                    fontSize: 16,
                    fontWeight: FontWeight.w600,
                    color: GHt.text,
                  ),
                ),
              ),
              ?trailing,
            ],
          ),
          if (body != null) ...[
            const SizedBox(height: 10),
            Text(
              body!,
              style: const TextStyle(fontSize: 14, height: 1.5, color: GHt.textDim),
            ),
          ],
          if (child != null) ...[
            const SizedBox(height: 16),
            child!,
          ],
        ],
      ),
    );
  }
}

/// A single dark stat tile (value + label) used in 2-up rows on detail screens.
class GHStatTile extends StatelessWidget {
  final String value;
  final String label;
  final Color? valueColor;
  const GHStatTile({super.key, required this.value, required this.label, this.valueColor});

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 16),
      decoration: BoxDecoration(
        color: GHt.tile,
        borderRadius: BorderRadius.circular(GHt.rTile),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            value,
            style: TextStyle(
              fontSize: 26,
              fontWeight: FontWeight.w400,
              color: valueColor ?? GHt.text,
              height: 1.0,
            ),
          ),
          const SizedBox(height: 6),
          Text(label, style: const TextStyle(fontSize: 13, color: GHt.textDim)),
        ],
      ),
    );
  }
}

/// A row of [GHStatTile]s with even spacing.
class GHStatRow extends StatelessWidget {
  final List<Widget> tiles;
  const GHStatRow({super.key, required this.tiles});

  @override
  Widget build(BuildContext context) {
    final ch = <Widget>[];
    for (var i = 0; i < tiles.length; i++) {
      ch.add(Expanded(child: tiles[i]));
      if (i < tiles.length - 1) ch.add(const SizedBox(width: 12));
    }
    return Row(crossAxisAlignment: CrossAxisAlignment.stretch, children: ch);
  }
}

/// One bar for [GHMiniBars]. A null [value] renders as an empty gap (no data).
class GHBar {
  final double? value;
  final bool highlight;
  const GHBar(this.value, {this.highlight = false});
}

/// A minimal dark bar chart (history sparkline) for the detail screens.
/// Bars scale between [min]..[max]; the highlighted bar uses [accent].
class GHMiniBars extends StatelessWidget {
  final List<GHBar> bars;
  final double min;
  final double max;
  final Color accent;
  final double height;
  final String? leftCap;
  final String? rightCap;
  final String? centerCap;

  const GHMiniBars({
    super.key,
    required this.bars,
    required this.min,
    required this.max,
    this.accent = GHt.blue,
    this.height = 140,
    this.leftCap,
    this.rightCap,
    this.centerCap,
  });

  @override
  Widget build(BuildContext context) {
    final span = (max - min).abs() < 1e-9 ? 1.0 : (max - min);
    return Container(
      padding: const EdgeInsets.fromLTRB(14, 14, 14, 12),
      decoration: BoxDecoration(
        color: GHt.tile,
        borderRadius: BorderRadius.circular(GHt.rTile),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          SizedBox(
            height: height,
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                for (final b in bars)
                  Expanded(
                    child: Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 1.5),
                      child: b.value == null
                          ? const SizedBox.shrink()
                          : Align(
                              alignment: Alignment.bottomCenter,
                              child: FractionallySizedBox(
                                heightFactor:
                                    ((b.value! - min) / span).clamp(0.03, 1.0),
                                child: Container(
                                  decoration: BoxDecoration(
                                    color: b.highlight
                                        ? accent
                                        : accent.withValues(alpha: 0.45),
                                    borderRadius: BorderRadius.circular(4),
                                  ),
                                ),
                              ),
                            ),
                    ),
                  ),
              ],
            ),
          ),
          if (leftCap != null || rightCap != null || centerCap != null) ...[
            const SizedBox(height: 10),
            Row(
              children: [
                Expanded(
                  child: Text(leftCap ?? '',
                      style: const TextStyle(fontSize: 11, color: GHt.textFaint)),
                ),
                if (centerCap != null)
                  Expanded(
                    flex: 2,
                    child: Text(centerCap!,
                        textAlign: TextAlign.center,
                        style: const TextStyle(fontSize: 11, color: GHt.textDim)),
                  ),
                Expanded(
                  child: Text(rightCap ?? '',
                      textAlign: TextAlign.right,
                      style: const TextStyle(fontSize: 11, color: GHt.textFaint)),
                ),
              ],
            ),
          ],
        ],
      ),
    );
  }
}

/// An info/note pill row used at the bottom of detail screens to explain data
/// gaps the GH way ("Keine Daten" reasons, baselines, etc.).
class GHNote extends StatelessWidget {
  final String text;
  final IconData icon;
  const GHNote({super.key, required this.text, this.icon = Icons.info_outline});

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(top: 24),
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
        decoration: BoxDecoration(
          color: GHt.tile,
          borderRadius: BorderRadius.circular(GHt.rPill),
        ),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Icon(icon, size: 16, color: GHt.textDim),
            const SizedBox(width: 10),
            Expanded(
              child: Text(text,
                  style: const TextStyle(fontSize: 12.5, height: 1.4, color: GHt.textDim)),
            ),
          ],
        ),
      ),
    );
  }
}
