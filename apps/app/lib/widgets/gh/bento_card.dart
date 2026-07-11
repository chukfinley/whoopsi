import 'package:flutter/material.dart';
import '../../theme/gh_theme.dart';
import 'weekday_dots.dart';

/// A single tile from the Google Health "Gesundheit" 2-column bento grid.
///
/// Anatomy (top→bottom, matching the reference screenshots):
///   • title          (small dim label, e.g. "Verbrannte Kalorien")
///   • value          (large light-weight number, e.g. "237 kcal" / "Keine Daten")
///   • accent line    (thin colored underline directly under the value)
///   • weekday dots   (S S M D M D F row, one highlighted)
///   • pill label     (small dark pill, e.g. "Noch 2.213 kcal" / "Keine Daten")
///
/// Any of the lower elements can be omitted. Tapping opens the detail screen.
class BentoCard extends StatelessWidget {
  final String title;
  final String value;

  /// Optional unit appended after [value] in a smaller weight (e.g. "von 5").
  final String? valueSuffix;

  /// Color of the thin accent underline. null hides it.
  final Color? accent;

  /// 0..6 weekday to highlight, or null to hide the weekday row entirely.
  final int? activeWeekday;

  /// Draw the connected-dot variant of the weekday row.
  final bool dottedWeekday;

  /// Small pill label under the dots (e.g. "Keine Daten"). null hides it.
  final String? pill;

  final bool empty; // dim the value when no data
  final double minHeight;
  final VoidCallback? onTap;

  /// Optional custom footer (replaces dots+pill), used for the bar-graph cards
  /// (Schritte / Trainingstage).
  final Widget? footer;

  const BentoCard({
    super.key,
    required this.title,
    required this.value,
    this.valueSuffix,
    this.accent,
    this.activeWeekday,
    this.dottedWeekday = false,
    this.pill,
    this.empty = false,
    this.minHeight = 168,
    this.onTap,
    this.footer,
  });

  @override
  Widget build(BuildContext context) {
    return Material(
      color: GHt.tile,
      borderRadius: BorderRadius.circular(GHt.rTile),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: onTap,
        child: ConstrainedBox(
          constraints: BoxConstraints(minHeight: minHeight),
          child: Padding(
            padding: const EdgeInsets.fromLTRB(16, 16, 16, 14),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  title,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(
                    fontSize: 14,
                    fontWeight: FontWeight.w500,
                    color: GHt.text,
                  ),
                ),
                const SizedBox(height: 6),
                Text.rich(
                  TextSpan(
                    text: value,
                    style: TextStyle(
                      fontSize: empty ? 26 : 28,
                      height: 1.05,
                      fontWeight: FontWeight.w400,
                      color: empty ? GHt.textDim : GHt.text,
                      letterSpacing: -0.5,
                    ),
                    children: [
                      if (valueSuffix != null)
                        TextSpan(
                          text: ' $valueSuffix',
                          style: const TextStyle(
                            fontSize: 19,
                            fontWeight: FontWeight.w400,
                            color: GHt.text,
                          ),
                        ),
                    ],
                  ),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                ),
                if (accent != null) ...[
                  const SizedBox(height: 12),
                  Container(
                    height: 3,
                    decoration: BoxDecoration(
                      color: accent,
                      borderRadius: BorderRadius.circular(2),
                    ),
                  ),
                ],
                const Spacer(),
                if (footer != null)
                  footer!
                else ...[
                  if (activeWeekday != null) ...[
                    WeekdayDots(
                      activeIndex: activeWeekday,
                      dotted: dottedWeekday,
                      accent: accent ?? GHt.blue,
                    ),
                    const SizedBox(height: 12),
                  ],
                  if (pill != null)
                    Align(
                      alignment: Alignment.centerLeft,
                      child: Container(
                        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                        decoration: BoxDecoration(
                          color: GHt.pill,
                          borderRadius: BorderRadius.circular(14),
                        ),
                        child: Text(
                          pill!,
                          style: const TextStyle(
                            fontSize: 12,
                            fontWeight: FontWeight.w500,
                            color: GHt.text,
                          ),
                        ),
                      ),
                    ),
                ],
              ],
            ),
          ),
        ),
      ),
    );
  }
}
