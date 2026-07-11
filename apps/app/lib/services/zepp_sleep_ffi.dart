/// dart:ffi binding to the reverse-engineered Zepp/Amazfit native sleep-staging
/// algorithm (`libzeppsleep.so`, a thin wrapper around the original Huami
/// `libdataProcess.so` — see app/ZEPP_ALGO_INTEGRATION.md).
///
/// ARM64 / bionic only: the .so files live in
/// `android/app/src/main/jniLibs/arm64-v8a/` and load natively on an Android
/// device. On desktop/x86 (or any non-Android host) [available] is false and
/// callers fall back to the built-in Dart stager — we never emulate.
///
/// ABI:
///   typedef struct { int start, stop, mode; } ZeppStage;  // mode 5=DEEP 4=LIGHT 8=REM 7=AWAKE 3=NONWEAR
///   int zepp_run_sleep(const uint8_t* hr_prev, const uint8_t* hr_target,
///                      const uint8_t* algo_prev, const uint8_t* algo_target, const uint8_t* algo_next,
///                      int gender,int height,int weight,int age,int goal,
///                      ZeppStage* out, int max_out);   // returns segment count
library;

import 'dart:ffi';
import 'dart:io';

import 'package:ffi/ffi.dart';

/// One run-length-encoded stage segment, in target-day minute indices
/// (0 = local midnight). `mode` is the raw Zepp code.
class ZeppStageSeg {
  final int start; // minute index, inclusive
  final int stop; // minute index, inclusive
  final int mode; // 5=DEEP 4=LIGHT 8=REM 7=AWAKE 3=NONWEAR
  const ZeppStageSeg(this.start, this.stop, this.mode);
}

typedef _RunNative = Int32 Function(
    Pointer<Uint8>, Pointer<Uint8>, Pointer<Uint8>, Pointer<Uint8>, Pointer<Uint8>,
    Int32, Int32, Int32, Int32, Int32, Pointer<Int32>, Int32);
typedef _RunDart = int Function(
    Pointer<Uint8>, Pointer<Uint8>, Pointer<Uint8>, Pointer<Uint8>, Pointer<Uint8>,
    int, int, int, int, int, Pointer<Int32>, int);

const int kMinutesPerDay = 1440;
const int kAlgoBytes = kMinutesPerDay * 7; // 7-byte/min algo array
const int kHrMissing = 254;

class ZeppSleepFfi {
  static _RunDart? _run;
  static bool _tried = false;

  /// True if the native lib is present and usable (Android arm64 only).
  static bool get available {
    _ensure();
    return _run != null;
  }

  static void _ensure() {
    if (_tried) return;
    _tried = true;
    if (!Platform.isAndroid) return; // arm64 bionic .so won't load elsewhere
    try {
      final lib = DynamicLibrary.open('libzeppsleep.so');
      _run = lib.lookupFunction<_RunNative, _RunDart>('zepp_run_sleep');
    } catch (_) {
      _run = null; // graceful: caller falls back to the Dart stager
    }
  }

  /// Run the native algorithm. Returns [] if the lib is unavailable.
  ///
  /// [hrTarget] required, 1440 bpm/min (254 = missing). [hrPrev] strongly
  /// recommended (the HR sleep path needs both prev & target HR present).
  /// [algoTarget]/[algoPrev]: 7*1440 byte arrays `[sportMode,activity,steps,
  /// retain,posture,deepProb,remProb]`; pass null to let the lib blank-fill.
  static List<ZeppStageSeg> run({
    required List<int> hrTarget,
    List<int>? hrPrev,
    List<int>? algoTarget,
    List<int>? algoPrev,
    int gender = 1,
    int height = 175,
    int weight = 70,
    int age = 30,
    int goal = 8000,
    int maxOut = 512,
  }) {
    _ensure();
    final run = _run;
    if (run == null) return const [];

    Pointer<Uint8> u8(List<int>? src, int len) {
      if (src == null) return nullptr;
      final p = calloc<Uint8>(len);
      final v = p.asTypedList(len);
      for (var i = 0; i < len && i < src.length; i++) {
        v[i] = src[i] & 0xff;
      }
      return p;
    }

    final pHrT = u8(hrTarget, kMinutesPerDay);
    final pHrP = u8(hrPrev, kMinutesPerDay);
    final pAlT = u8(algoTarget, kAlgoBytes);
    final pAlP = u8(algoPrev, kAlgoBytes);
    final pOut = calloc<Int32>(maxOut * 3);
    try {
      final n = run(pHrP, pHrT, pAlP, pAlT, nullptr,
          gender, height, weight, age, goal, pOut, maxOut);
      final out = <ZeppStageSeg>[];
      final v = pOut.asTypedList(maxOut * 3);
      for (var i = 0; i < n && i < maxOut; i++) {
        out.add(ZeppStageSeg(v[i * 3], v[i * 3 + 1], v[i * 3 + 2]));
      }
      return out;
    } catch (_) {
      return const [];
    } finally {
      if (pHrT != nullptr) calloc.free(pHrT);
      if (pHrP != nullptr) calloc.free(pHrP);
      if (pAlT != nullptr) calloc.free(pAlT);
      if (pAlP != nullptr) calloc.free(pAlP);
      calloc.free(pOut);
    }
  }
}
