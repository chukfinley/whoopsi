import 'package:flutter/material.dart';
import '../../theme/gh_theme.dart';

/// The "S S M D M D F" weekday row from Google Health metric cards.
///
/// Seven single-letter labels (German weekday initials, Sun→Sat-ish layout the
/// real app uses: S S M D M D F). The currently-selected weekday is shown in a
/// dark pill. Optionally a thin connecting line of dots is drawn behind the
/// letters (the "trend dots" variant in the Kohlenhydrate/Fett cards).
class WeekdayDots extends StatelessWidget {
  /// 0..6 index of the highlighted weekday, or null for none.
  final int? activeIndex;

  /// Draw the connected blue dot line behind the letters.
  final bool dotted;

  /// Color of the connecting dots / active letter accent.
  final Color accent;

  const WeekdayDots({
    super.key,
    required this.activeIndex,
    this.dotted = false,
    this.accent = GHt.blue,
  });

  // German weekday initials as the GH app renders them.
  static const _labels = ['S', 'S', 'M', 'D', 'M', 'D', 'F'];

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      height: 22,
      child: Stack(
        alignment: Alignment.center,
        children: [
          if (dotted)
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 6),
              child: Row(
                children: List.generate(7, (i) {
                  return Expanded(
                    child: Row(
                      children: [
                        Container(
                          width: 5,
                          height: 5,
                          decoration: BoxDecoration(
                            color: accent,
                            shape: BoxShape.circle,
                          ),
                        ),
                        if (i < 6)
                          Expanded(
                            child: Container(height: 2, color: accent.withValues(alpha: 0.55)),
                          ),
                      ],
                    ),
                  );
                }),
              ),
            ),
          Row(
            children: List.generate(7, (i) {
              final active = i == activeIndex;
              return Expanded(
                child: Center(
                  child: Container(
                    width: 18,
                    height: 18,
                    alignment: Alignment.center,
                    decoration: active
                        ? const BoxDecoration(color: GHt.pill, shape: BoxShape.circle)
                        : null,
                    child: Text(
                      _labels[i],
                      style: TextStyle(
                        fontSize: 11.5,
                        height: 1.0,
                        fontWeight: active ? FontWeight.w700 : FontWeight.w400,
                        color: active ? GHt.text : GHt.textDim,
                      ),
                    ),
                  ),
                ),
              );
            }),
          ),
        ],
      ),
    );
  }
}
