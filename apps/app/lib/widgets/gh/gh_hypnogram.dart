import 'package:flutter/material.dart';
import '../../models/night.dart';
import '../../theme/gh_theme.dart';
import '../../ui/theme/bevel_theme.dart' show fmtClock;

/// Google-Health style sleep-stage timeline + legend.
///
/// Renders the night's [SleepSegment]s as a horizontal stacked bar where each
/// segment is a stage-colored block, with bedtime → wake clock labels beneath,
/// followed by a per-stage minutes/percent legend. Stages are stacked in four
/// lanes (Wach / REM / Leicht / Tief) like a hypnogram band.
class GHHypnogram extends StatelessWidget {
  final Night night;
  const GHHypnogram({super.key, required this.night});

  @override
  Widget build(BuildContext context) {
    final segs = night.segments;
    if (segs.isEmpty) return const SizedBox.shrink();

    final t0 = segs.first.startMs;
    final t1 = segs.last.endMs;
    final span = (t1 - t0).clamp(1, 1 << 62);

    // Lane order (top→bottom) matching hypnogram convention.
    const lanes = [0, 3, 1, 2]; // Wach, REM, Leicht, Tief

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        // Hypnogram band: 4 lanes, blocks placed by time within each lane.
        SizedBox(
          height: 132,
          child: LayoutBuilder(
            builder: (context, c) {
              final w = c.maxWidth;
              const laneH = 26.0;
              const laneGap = 8.0;
              final children = <Widget>[];
              for (var li = 0; li < lanes.length; li++) {
                final stage = lanes[li];
                final top = li * (laneH + laneGap);
                for (final s in segs) {
                  if (s.stage != stage) continue;
                  final left = (s.startMs - t0) / span * w;
                  final width = (s.endMs - s.startMs) / span * w;
                  children.add(Positioned(
                    left: left,
                    top: top,
                    width: width < 2 ? 2 : width,
                    height: laneH,
                    child: Container(
                      decoration: BoxDecoration(
                        color: GHt.stageColor(stage),
                        borderRadius: BorderRadius.circular(5),
                      ),
                    ),
                  ));
                }
              }
              return Stack(children: children);
            },
          ),
        ),
        const SizedBox(height: 8),
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            Text(fmtClock(t0),
                style: const TextStyle(fontSize: 12, color: GHt.textDim)),
            Text(fmtClock(t1),
                style: const TextStyle(fontSize: 12, color: GHt.textDim)),
          ],
        ),
        const SizedBox(height: 20),
        _legend(),
      ],
    );
  }

  Widget _legend() {
    final m = night.mins;
    final total = m.inBed <= 0 ? 1.0 : m.inBed;
    Widget row(int stage, double mins) {
      final pct = (mins / total * 100).round();
      final h = mins ~/ 60;
      final mm = (mins % 60).round();
      return Padding(
        padding: const EdgeInsets.symmetric(vertical: 7),
        child: Row(
          children: [
            Container(
              width: 12,
              height: 12,
              decoration: BoxDecoration(
                color: GHt.stageColor(stage),
                borderRadius: BorderRadius.circular(3),
              ),
            ),
            const SizedBox(width: 12),
            Expanded(
              child: Text(GHt.stageLabel(stage),
                  style: const TextStyle(fontSize: 14, color: GHt.text)),
            ),
            Text('${h}h ${mm}m',
                style: const TextStyle(
                    fontSize: 14, fontWeight: FontWeight.w600, color: GHt.text)),
            const SizedBox(width: 10),
            SizedBox(
              width: 44,
              child: Text('$pct%',
                  textAlign: TextAlign.right,
                  style: const TextStyle(fontSize: 14, color: GHt.textDim)),
            ),
          ],
        ),
      );
    }

    return Column(
      children: [
        row(0, m.awake),
        row(3, m.rem),
        row(1, m.light),
        row(2, m.deep),
      ],
    );
  }
}
