import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import 'package:open_whoop/data/night_repository.dart';
import 'package:open_whoop/data/strap_provider.dart';
import 'package:open_whoop/models/night.dart';
import 'package:open_whoop/ui/screens/today_screen.dart';
import 'package:open_whoop/ui/screens/strain_screen.dart';
import 'package:open_whoop/ui/screens/recovery_screen.dart';
import 'package:open_whoop/ui/screens/energy_screen.dart';
import 'package:open_whoop/ui/screens/bio_age_screen.dart';
import 'package:open_whoop/ui/screens/gh_sleep_screen.dart';
import 'package:open_whoop/ui/screens/stress_screen.dart';
import 'package:open_whoop/ui/screens/metric_detail_screen.dart';
import 'package:open_whoop/theme/gh_theme.dart';

/// Dark scaffold background shared with the UI screens (Google Health dark).
const Color kScaffoldBackground = GHt.bg;

/// Root of the offline app. Watches [NightRepository] and renders either:
///  - an empty state (fresh install, no nights yet), or
///  - the day-navigable [HomeScreen] for the selected night, pushing detail
///    screens (Strain / Recovery / Energy / Bio / Sleep / MetricDetail) on top.
class AppRoot extends StatefulWidget {
  const AppRoot({super.key});

  @override
  State<AppRoot> createState() => _AppRootState();
}

class _AppRootState extends State<AppRoot> {
  /// Index into the chronological nights list currently being shown.
  /// Defaults to the latest night and follows new data as it arrives.
  int? _index;
  bool _autoTried = false;

  @override
  void initState() {
    super.initState();
    // Auto-connect to the strap on launch — never strand the user on a
    // "connect" screen. Runs once; the status strip lets them retry/sync.
    WidgetsBinding.instance.addPostFrameCallback((_) => _autoConnect());
  }

  Future<void> _autoConnect() async {
    if (_autoTried) return;
    _autoTried = true;
    final strap = context.read<StrapProvider>();
    if (!strap.connected) {
      try {
        await strap.connect();
      } catch (_) {/* status strip shows the failure; user can retry */}
    }
  }

  @override
  Widget build(BuildContext context) {
    final repo = context.watch<NightRepository>();
    final nights = repo.nights;

    final Widget content;
    if (nights.isEmpty) {
      content = _EmptyState(computing: repo.computing, status: repo.status);
    } else {
      content = _homeFor(context, nights);
    }
    // Always-visible thin strap status strip (connection · battery · HR).
    return Column(
      children: [
        SafeArea(bottom: false, child: const _StatusStrip()),
        Expanded(
          child: MediaQuery.removePadding(
            context: context,
            removeTop: true,
            child: content,
          ),
        ),
      ],
    );
  }

  Widget _homeFor(BuildContext context, List<Night> nights) {

    // Clamp / initialise index; default to latest, and ride the head when the
    // user was already on the most-recent night and a newer one shows up.
    var index = _index ?? (nights.length - 1);
    if (index >= nights.length) index = nights.length - 1;
    if (index < 0) index = 0;

    // Sublist up to and including the selected night feeds trend sparklines so
    // the Today cards only chart data up to the day being viewed.
    final night = nights[index];
    final shown = nights.sublist(0, index + 1);
    final idx = index;

    final onPrev = idx > 0 ? () => setState(() => _index = idx - 1) : null;
    final onNext =
        idx < nights.length - 1 ? () => setState(() => _index = idx + 1) : null;

    return TodayScreen(
      night: night,
      history: shown,
      onOpen: (screen) => _open(context, screen, night, nights,
          isLatest: idx == nights.length - 1, onPrevDay: onPrev, onNextDay: onNext),
      // Day navigation: step through previously-computed nights.
      onPrevDay: onPrev,
      onNextDay: onNext,
    );
  }

  void _open(
    BuildContext context,
    String screen,
    Night night,
    List<Night> history, {
    bool isLatest = true,
    VoidCallback? onPrevDay,
    VoidCallback? onNextDay,
  }) {
    final nav = Navigator.of(context);
    Widget? page;

    void back() => nav.pop();
    // ‹ › step the underlying day and re-open the same detail screen in place,
    // so day-nav works consistently across every dark detail screen. Guarded by
    // the same enabled/disabled rules the caller passed in.
    final prev = onPrevDay == null ? null : () => _step(context, screen, -1);
    final next = onNextDay == null ? null : () => _step(context, screen, 1);

    switch (screen) {
      case 'strain':
        page = StrainScreen(
          night: night,
          history: history,
          onBack: back,
          isLatest: isLatest,
          onPrevDay: prev,
          onNextDay: next,
        );
        break;
      case 'recovery':
        page = RecoveryScreen(
          night: night,
          history: history,
          onBack: back,
          isLatest: isLatest,
          onPrevDay: prev,
          onNextDay: next,
          onOpenSleep: () {
            nav.pop();
            _open(context, 'sleep', night, history,
                isLatest: isLatest, onPrevDay: onPrevDay, onNextDay: onNextDay);
          },
        );
        break;
      case 'energy':
        page = EnergyScreen(
          night: night,
          history: history,
          onBack: back,
          isLatest: isLatest,
          onPrevDay: prev,
          onNextDay: next,
        );
        break;
      case 'stress':
        page = StressScreen(
          night: night,
          history: history,
          onBack: back,
          isLatest: isLatest,
          onPrevDay: prev,
          onNextDay: next,
        );
        break;
      case 'bio':
      case 'bioage':
      case 'bio_age':
        page = BioAgeScreen(
          night: night,
          history: history,
          onBack: back,
          isLatest: isLatest,
          onPrevDay: prev,
          onNextDay: next,
        );
        break;
      case 'sleep':
        page = GHSleepScreen(
          night: night,
          onBack: back,
          isLatest: isLatest,
          onPrevDay: prev,
          onNextDay: next,
        );
        break;
      default:
        // Anything else is treated as a metric-detail key (e.g. 'sdnn', 'rhr').
        page = MetricDetailScreen(
          metricKey: screen,
          night: night,
          history: history,
          onBack: back,
          isLatest: isLatest,
          onPrevDay: prev,
          onNextDay: next,
        );
    }

    nav.push(MaterialPageRoute(builder: (_) => page!));
  }

  /// Step the selected day by [delta] and re-open [screen] in place, so the ‹ ›
  /// day-nav on any dark detail screen navigates between nights. Clamped to the
  /// available range.
  void _step(BuildContext context, String screen, int delta) {
    final repo = context.read<NightRepository>();
    final nights = repo.nights;
    if (nights.isEmpty) return;
    final cur = (_index ?? (nights.length - 1)).clamp(0, nights.length - 1);
    final nextIdx = (cur + delta).clamp(0, nights.length - 1);
    if (nextIdx == cur) return;
    setState(() => _index = nextIdx);
    final nav = Navigator.of(context);
    nav.pop(); // remove the current detail route
    _open(context, screen, nights[nextIdx], nights.sublist(0, nextIdx + 1),
        isLatest: nextIdx == nights.length - 1,
        onPrevDay: nextIdx > 0 ? () {} : null,
        onNextDay: nextIdx < nights.length - 1 ? () {} : null);
  }
}

/// Thin always-on status strip: strap connection · battery · charging · live HR.
/// Tap to sync (when connected) or connect (when not).
class _StatusStrip extends StatelessWidget {
  const _StatusStrip();

  @override
  Widget build(BuildContext context) {
    final strap = context.watch<StrapProvider>();
    final connected = strap.connected;
    final busy = strap.syncing;
    final batt = strap.batteryLevel;

    final Color dot = busy
        ? const Color(0xFFF0B53C)
        : connected
            ? const Color(0xFF5FB83D)
            : const Color(0xFFB0B8C2);

    // Top label is device-centric only (sync progress lives on the 2nd line, so
    // it is never shown twice).
    final String label = connected
        ? (strap.deviceName.isNotEmpty ? strap.deviceName : 'WHOOP strap')
        : 'Tap to connect';

    String dayOf(int sec) {
      if (sec <= 0) return '';
      final d = DateTime.fromMillisecondsSinceEpoch(sec * 1000);
      const m = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
      return '${d.day} ${m[d.month - 1]}';
    }

    IconData battIcon() {
      if (strap.isCharging) return Icons.battery_charging_full;
      if (batt <= 0) return Icons.battery_unknown;
      if (batt >= 90) return Icons.battery_full;
      if (batt >= 60) return Icons.battery_5_bar;
      if (batt >= 35) return Icons.battery_3_bar;
      if (batt >= 15) return Icons.battery_2_bar;
      return Icons.battery_1_bar;
    }

    // Sync-progress line shows the DAY currently being pulled + new-record count.
    final syncDay = dayOf(strap.syncMaxTimestamp);
    final progress = syncDay.isNotEmpty
        ? 'Tag $syncDay · ${strap.syncNewRecords} neu'
        : (strap.syncStatus.isNotEmpty ? strap.syncStatus : 'Synchronisiere…');

    return Material(
      color: GHt.bg,
      child: Container(
        padding: const EdgeInsets.fromLTRB(14, 6, 8, 6),
        decoration: const BoxDecoration(
          border: Border(bottom: BorderSide(color: GHt.tile)),
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Row(
              children: [
                Container(
                  width: 9,
                  height: 9,
                  decoration: BoxDecoration(color: dot, shape: BoxShape.circle),
                ),
                const SizedBox(width: 8),
                Flexible(
                  child: Text(
                    label,
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(
                      fontSize: 12.5,
                      fontWeight: FontWeight.w600,
                      color: GHt.textDim,
                    ),
                  ),
                ),
                const Spacer(),
                if (connected && strap.isHrLive && strap.heartRate > 0) ...[
                  const Icon(Icons.favorite, size: 13, color: Color(0xFFE8604C)),
                  const SizedBox(width: 3),
                  Text('${strap.heartRate}',
                      style: const TextStyle(
                          fontSize: 12.5,
                          fontWeight: FontWeight.w700,
                          color: GHt.text)),
                  const SizedBox(width: 10),
                ],
                if (connected)
                  // Tap the battery → dedicated Device / Sync screen.
                  GestureDetector(
                    behavior: HitTestBehavior.opaque,
                    onTap: () => Navigator.of(context).push(
                      MaterialPageRoute(builder: (_) => const DeviceScreen()),
                    ),
                    child: Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 2),
                      child: Row(mainAxisSize: MainAxisSize.min, children: [
                        Icon(battIcon(), size: 16, color: GHt.textDim),
                        const SizedBox(width: 3),
                        Text(batt > 0 ? '$batt%' : '—',
                            style: const TextStyle(
                                fontSize: 12.5,
                                fontWeight: FontWeight.w700,
                                color: GHt.text)),
                        const SizedBox(width: 2),
                        const Icon(Icons.chevron_right, size: 15, color: GHt.textFaint),
                      ]),
                    ),
                  )
                else
                  const Padding(
                    padding: EdgeInsets.only(right: 6),
                    child: Icon(Icons.bluetooth_disabled,
                        size: 16, color: GHt.textFaint),
                  ),
                const SizedBox(width: 4),
                // No manual sync button — the app auto-syncs (on connect + every
                // 30 min). A small spinner shows only while a sync is running.
                if (busy)
                  const SizedBox(
                    width: 14,
                    height: 14,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  ),
              ],
            ),
            // Second line: live sync progress, only while a sync runs.
            if (busy) ...[
              const SizedBox(height: 6),
              Row(
                children: [
                  const SizedBox(
                    width: 12,
                    height: 12,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      progress.isNotEmpty ? progress : 'Synchronisiere…',
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                          fontSize: 11.5, color: GHt.textDim),
                    ),
                  ),
                ],
              ),
            ],
          ],
        ),
      ),
    );
  }
}

/// Friendly fresh-install screen: prompt the user to connect their strap.
class _EmptyState extends StatelessWidget {
  const _EmptyState({required this.computing, required this.status});

  final bool computing;
  final String status;

  @override
  Widget build(BuildContext context) {
    final strap = context.watch<StrapProvider>();
    final busy = computing || strap.syncing;

    return Scaffold(
      backgroundColor: kScaffoldBackground,
      body: SafeArea(
        child: Center(
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 32),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Icon(Icons.watch_outlined, size: 72, color: Color(0xFF6B7785)),
                const SizedBox(height: 24),
                const Text(
                  'No data yet',
                  style: TextStyle(
                    fontSize: 22,
                    fontWeight: FontWeight.w700,
                    color: GHt.text,
                  ),
                ),
                const SizedBox(height: 12),
                const Text(
                  'Connect your strap and sync to begin — your scores learn as data comes in.',
                  textAlign: TextAlign.center,
                  style: TextStyle(fontSize: 15, height: 1.4, color: GHt.textDim),
                ),
                const SizedBox(height: 32),
                FilledButton.icon(
                  onPressed: busy
                      ? null
                      : () async {
                          if (!strap.connected) {
                            await strap.connect();
                          } else {
                            await strap.sync(full: true);
                          }
                        },
                  icon: busy
                      ? const SizedBox(
                          width: 18,
                          height: 18,
                          child: CircularProgressIndicator(strokeWidth: 2),
                        )
                      : const Icon(Icons.bluetooth_searching),
                  label: Text(busy
                      ? 'Working...'
                      : (strap.connected ? 'Sync now' : 'Connect & sync')),
                ),
                const SizedBox(height: 16),
                Text(
                  busy ? (status.isNotEmpty ? status : strap.syncPhaseMessage) : strap.status,
                  textAlign: TextAlign.center,
                  style: const TextStyle(fontSize: 13, color: GHt.textDim),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

/// Dedicated Device / Sync screen — reached by tapping the battery in the status
/// strip. Shows battery, connection, the strap's on-device data range + trim
/// cursor (how far it has been consumed), live sync progress, and sync controls.
class DeviceScreen extends StatelessWidget {
  const DeviceScreen({super.key});

  static String _fmt(int sec) {
    if (sec <= 0) return '—';
    final d = DateTime.fromMillisecondsSinceEpoch(sec * 1000);
    String two(int n) => n.toString().padLeft(2, '0');
    const m = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
    return '${d.day} ${m[d.month - 1]} ${two(d.hour)}:${two(d.minute)}';
  }

  @override
  Widget build(BuildContext context) {
    return Consumer<StrapProvider>(
      builder: (context, strap, _) {
        final connected = strap.connected;
        final busy = strap.syncing;
        final batt = strap.batteryLevel;
        final c = strap.isCharging;

        Widget tile(String k, String v, {Color? vc}) => Padding(
              padding: const EdgeInsets.symmetric(vertical: 9),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Text(k, style: const TextStyle(color: GHt.textDim, fontSize: 14)),
                  Flexible(
                    child: Text(v,
                        textAlign: TextAlign.right,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(
                            fontWeight: FontWeight.w700,
                            fontSize: 14,
                            color: vc ?? GHt.text)),
                  ),
                ],
              ),
            );
        Widget card(List<Widget> ch) => Container(
              margin: const EdgeInsets.only(bottom: 14),
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 4),
              decoration: BoxDecoration(
                color: GHt.tile,
                borderRadius: BorderRadius.circular(18),
                boxShadow: const [
                  BoxShadow(color: Color(0x14283750), blurRadius: 20, offset: Offset(0, 6)),
                ],
              ),
              child: Column(children: ch),
            );

        return Scaffold(
          backgroundColor: kScaffoldBackground,
          appBar: AppBar(
            backgroundColor: kScaffoldBackground,
            elevation: 0,
            foregroundColor: GHt.text,
            title: const Text('Device & Sync',
                style: TextStyle(fontWeight: FontWeight.w800, color: GHt.text)),
          ),
          body: ListView(
            padding: const EdgeInsets.fromLTRB(16, 8, 16, 40),
            children: [
              // Battery hero
              Container(
                margin: const EdgeInsets.only(bottom: 16),
                padding: const EdgeInsets.symmetric(vertical: 22),
                decoration: BoxDecoration(
                  color: GHt.tile,
                  borderRadius: BorderRadius.circular(20),
                  boxShadow: const [
                    BoxShadow(color: Color(0x14283750), blurRadius: 20, offset: Offset(0, 6)),
                  ],
                ),
                child: Column(children: [
                  Icon(c ? Icons.battery_charging_full : Icons.battery_full,
                      size: 40,
                      color: batt > 20 ? const Color(0xFF5FB83D) : const Color(0xFFE8604C)),
                  const SizedBox(height: 8),
                  Text(batt > 0 ? '$batt%' : '—',
                      style: const TextStyle(fontSize: 40, fontWeight: FontWeight.w800)),
                  Text(c ? 'Charging' : (connected ? 'Battery' : 'Disconnected'),
                      style: const TextStyle(color: GHt.textDim)),
                ]),
              ),

              card([
                tile('Status', connected ? 'Connected' : 'Disconnected',
                    vc: connected ? const Color(0xFF5FB83D) : const Color(0xFFE8604C)),
                tile('Device', strap.deviceName.isNotEmpty ? strap.deviceName : 'WHOOP'),
                if (strap.firmwareInfo.isNotEmpty) tile('Firmware', strap.firmwareInfo),
                if (strap.isHrLive && strap.heartRate > 0)
                  tile('Live HR', '${strap.heartRate} bpm', vc: const Color(0xFFE8604C)),
              ]),

              // Strap on-device store: oldest available, newest, and the trim cursor.
              card([
                tile('Data on strap from', _fmt(strap.dataRangeStart)),
                tile('… up to (newest)', _fmt(strap.dataRangeEnd)),
                tile('Trim cursor (consumed to)', _fmt(strap.dataRangeStart)),
              ]),

              // Sync state
              card([
                tile('Sync', busy ? 'Running…' : 'Idle',
                    vc: busy ? const Color(0xFFF0B53C) : null),
                if (busy) tile('Currently pulling day', _fmt(strap.syncMaxTimestamp)),
                tile('New records this sync', '${strap.syncNewRecords}'),
                tile('Packets', '${strap.syncedPackets}'),
                if (strap.lastConnectedTime != null)
                  tile('Connected since',
                      _fmt(strap.lastConnectedTime!.millisecondsSinceEpoch ~/ 1000)),
              ]),

              const Padding(
                padding: EdgeInsets.fromLTRB(4, 2, 4, 16),
                child: Text(
                  'From now on, while only this app is connected, each sync resumes '
                  'from the trim cursor and pulls just the new data — the strap advances '
                  'its cursor as the app acknowledges each chunk.',
                  style: TextStyle(fontSize: 12.5, height: 1.45, color: GHt.textDim),
                ),
              ),

              Row(children: [
                Expanded(
                  child: FilledButton.icon(
                    onPressed: busy
                        ? null
                        : () => connected ? strap.sync() : strap.connect(),
                    icon: Icon(busy ? Icons.sync : Icons.sync, size: 18),
                    label: Text(busy ? 'Syncing…' : (connected ? 'Sync new' : 'Connect')),
                  ),
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: OutlinedButton.icon(
                    onPressed: (busy || !connected) ? null : () => strap.sync(full: true),
                    icon: const Icon(Icons.history, size: 18),
                    label: const Text('Full history'),
                  ),
                ),
              ]),
            ],
          ),
        );
      },
    );
  }
}
