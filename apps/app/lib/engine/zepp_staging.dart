/// Zepp/Amazfit native-algorithm sleep-staging backend.
///
/// Builds the per-minute input buffers the reverse-engineered Zepp algorithm
/// expects from one night's raw [SensorRecord]s, calls the native lib via
/// [ZeppSleepFfi], and maps the result to the app's [SleepSegment] contract.
///
/// IMPORTANT — VALIDATED LIMITATION (2026-06-19, see algorithms/algo_zepp/
/// validate_zepp.py + zepp_dashboard.html): on Whoop raw data the native Zepp
/// lib produces ZERO sleep stages — confirmed on 15 Whoop nights with ground
/// truth (0/15 staged). Two independent disassembly investigations of
/// libdataProcess.so proved the lib does NOT stage from HR/activity/HRV: it only
/// RLE-passes the band FIRMWARE's per-minute stage codes in algo byte0, and it
/// IGNORES the deep/REM probability bytes (5/6). Whoop never gives us firmware
/// stages, so `zepp_run_sleep` returns []. Even hand-feeding a pre-staging into
/// byte0 only reaches ~33% 4-stage accuracy because the lib's session-detection
/// pads the wake window with phantom stages — far below the Dart stager / algo12.
///
/// Net effect on device: this function almost always returns `[]`, and the
/// caller (NightBuilder) falls back to the Dart stager — which is the staging
/// the user actually sees. The "accurate some days / nonsense other days"
/// behaviour comes from the Dart fallback, NOT this backend. RECOMMENDATION:
/// set NightBuilder.useZeppBackend=false (the Zepp backend cannot stage Whoop
/// data). Kept as a selectable backend for completeness only.
///
/// Activity encoding uses GYRO, not accel `movement`: on Whoop data accel
/// `|‖a‖-1g|` does NOT separate sleep from wake (sleep ~0.36 vs day ~0.45),
/// while gyro does (~8x quieter in sleep) — so gyro is the only encoding that
/// could drive the lib's activity sleep-gate if it ever staged.
library;

import '../models/night.dart';
import '../models/sensor_record.dart';
import '../services/zepp_sleep_ffi.dart';

// App stage ints (match SleepSegment.stage): 0=Awake 1=Light 2=Deep 3=REM.
const Map<int, int> _zeppModeToStage = {
  5: 2, // DEEP
  4: 1, // LIGHT
  8: 3, // REM
  7: 0, // AWAKE
  9: 0, // user-edited awake
  // 3 = NONWEAR, 128 = separator -> skipped
};

/// Gyro->activity scale. The algo's sleep gate treats activity < 21 as
/// sleep-like; per-minute p90 |gyro| in quiet sleep is ~0.01-0.02, so SCALE=800
/// lands quiet sleep ~8-22 and daytime motion well above the gate.
/// (Validated server-side against the real lib, algorithms/algo_zepp.)
const double kActScale = 800.0;

/// Activity magnitude per sample = |gyro| (rotational motion). Accel-derived
/// `|‖a‖-1g|` is a dead end here (does not separate sleep from wake).
double _mag(SensorRecord r) => r.gyro.abs();

/// Stage one night via the native Zepp algorithm. [records] = the night's raw
/// sensor records (ideally spanning the full local day for HR baseline).
List<SleepSegment> stageNightZepp(
  List<SensorRecord> records, {
  int gender = 1,
  int height = 175,
  int weight = 70,
  int userAge = 30,
}) {
  if (!ZeppSleepFfi.available || records.length < 30) return const [];

  // Anchor the target day on the local calendar day of the sleep midpoint.
  final midTs = (records.first.timestamp + records.last.timestamp) ~/ 2;
  final mid = DateTime.fromMillisecondsSinceEpoch(midTs);
  final targetMidnight = DateTime(mid.year, mid.month, mid.day);
  final targetMidnightMs = targetMidnight.millisecondsSinceEpoch;
  final prevMidnightMs = targetMidnightMs - 86400 * 1000;

  // Per-minute buckets for target & prev day.
  final hrT = List<int>.filled(kMinutesPerDay, kHrMissing);
  final actT = List<int>.filled(kMinutesPerDay, 0);
  final hrP = List<int>.filled(kMinutesPerDay, kHrMissing);
  final actP = List<int>.filled(kMinutesPerDay, 0);

  final hrBuckT = List<List<int>>.generate(kMinutesPerDay, (_) => <int>[]);
  final mvBuckT = List<List<double>>.generate(kMinutesPerDay, (_) => <double>[]);
  final hrBuckP = List<List<int>>.generate(kMinutesPerDay, (_) => <int>[]);
  final mvBuckP = List<List<double>>.generate(kMinutesPerDay, (_) => <double>[]);

  for (final r in records) {
    final mT = (r.timestamp - targetMidnightMs) ~/ 60000;
    if (mT >= 0 && mT < kMinutesPerDay) {
      if (r.heartRate > 30 && r.heartRate <= 220) hrBuckT[mT].add(r.heartRate);
      mvBuckT[mT].add(_mag(r));
      continue;
    }
    final mP = (r.timestamp - prevMidnightMs) ~/ 60000;
    if (mP >= 0 && mP < kMinutesPerDay) {
      if (r.heartRate > 30 && r.heartRate <= 220) hrBuckP[mP].add(r.heartRate);
      mvBuckP[mP].add(_mag(r));
    }
  }

  void fill(List<List<int>> hb, List<List<double>> mb, List<int> hr, List<int> act) {
    for (var i = 0; i < kMinutesPerDay; i++) {
      final h = hb[i];
      if (h.isNotEmpty) {
        h.sort();
        hr[i] = h[h.length ~/ 2];
      }
      final m = mb[i];
      if (m.isNotEmpty) {
        m.sort();
        final p90 = m[(m.length * 9) ~/ 10];
        act[i] = (p90 * kActScale).round().clamp(0, 255);
      }
    }
  }

  fill(hrBuckT, mvBuckT, hrT, actT);
  fill(hrBuckP, mvBuckP, hrP, actP);

  List<int> algo(List<int> activity) {
    final b = List<int>.filled(kAlgoBytes, 0);
    for (var i = 0; i < kMinutesPerDay; i++) {
      b[i * 7 + 1] = activity[i]; // byte1 = activity; rest 0 (algo derives stages)
    }
    return b;
  }

  final segs = ZeppSleepFfi.run(
    hrTarget: hrT,
    hrPrev: hrP,
    algoTarget: algo(actT),
    algoPrev: algo(actP),
    gender: gender,
    height: height,
    weight: weight,
    age: userAge,
  );
  if (segs.isEmpty) return const [];

  final out = <SleepSegment>[];
  for (final s in segs) {
    final stage = _zeppModeToStage[s.mode];
    if (stage == null) continue;
    final startMs = targetMidnightMs + s.start * 60000;
    final endMs = targetMidnightMs + (s.stop + 1) * 60000;
    out.add(SleepSegment(stage, startMs, endMs));
  }
  return out;
}
