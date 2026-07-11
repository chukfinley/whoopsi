/// Shared data contract for the offline Bevel-style app.
///
/// A [Night] is the fully-computed result for one sleep+day cycle, produced by
/// the on-device engine (lib/engine/) from raw sensor records, persisted by the
/// repository (lib/data/), and rendered by the UI (lib/ui/).
///
/// All scores are 0–100 unless noted. Vitals are raw nightly aggregates.
/// `null` means "no data" (fresh install / missing sensor coverage).
library;

/// One contiguous sleep-stage segment of the hypnogram.
/// stage: 0=Awake, 1=Light(Core), 2=Deep, 3=REM.
class SleepSegment {
  final int stage;
  final int startMs; // epoch ms
  final int endMs; // epoch ms
  const SleepSegment(this.stage, this.startMs, this.endMs);

  double get minutes => (endMs - startMs) / 60000.0;

  Map<String, dynamic> toJson() => {'s': stage, 'b': startMs, 'e': endMs};
  factory SleepSegment.fromJson(Map<String, dynamic> j) =>
      SleepSegment((j['s'] as num).toInt(), (j['b'] as num).toInt(), (j['e'] as num).toInt());
}

/// Minutes spent in each stage for a night.
class StageMinutes {
  final double awake, light, deep, rem;
  const StageMinutes({this.awake = 0, this.light = 0, this.deep = 0, this.rem = 0});
  double get asleep => light + deep + rem;
  double get inBed => asleep + awake;

  Map<String, dynamic> toJson() => {'awake': awake, 'light': light, 'deep': deep, 'rem': rem};
  factory StageMinutes.fromJson(Map<String, dynamic> j) => StageMinutes(
        awake: (j['awake'] as num?)?.toDouble() ?? 0,
        light: (j['light'] as num?)?.toDouble() ?? 0,
        deep: (j['deep'] as num?)?.toDouble() ?? 0,
        rem: (j['rem'] as num?)?.toDouble() ?? 0,
      );
}

/// Fully computed metrics for one night/day. Mirrors the Bevel dashboard payload.
class Night {
  final String date; // 'YYYY-MM-DD' (local day the wake-up belongs to)
  final int startMs; // sleep onset epoch ms
  final int endMs; // wake epoch ms
  final List<SleepSegment> segments; // algo12-style hypnogram
  final StageMinutes mins;

  // Bevel scores (0–100; strain 0–21)
  final double? recovery;
  final double? sleep;
  final double? strain;
  final double? hours; // total asleep hours
  final double? stress;
  final String? stressBand; // 'low' | 'medium' | 'high'
  final double? energy; // energy bank 0–100

  // Raw nightly vitals
  final double? sdnn; // HRV SDNN ms (Apple-Watch-equivalent metric)
  final double? rmssd; // HRV RMSSD ms
  final double? rhr; // resting HR bpm (p5 of night HR)
  final double? hrn; // mean night HR bpm
  final double? hrMin; // min night HR bpm
  final double? spo2; // raw SpO2 (uncalibrated)
  final double? lfhf; // LF/HF autonomic balance
  final double? temp; // skin temp °C (may be null — not in BLE stream)
  final bool tempCarried;

  const Night({
    required this.date,
    required this.startMs,
    required this.endMs,
    required this.segments,
    required this.mins,
    this.recovery,
    this.sleep,
    this.strain,
    this.hours,
    this.stress,
    this.stressBand,
    this.energy,
    this.sdnn,
    this.rmssd,
    this.rhr,
    this.hrn,
    this.hrMin,
    this.spo2,
    this.lfhf,
    this.temp,
    this.tempCarried = false,
  });

  Map<String, dynamic> toJson() => {
        'date': date,
        'start': startMs,
        'end': endMs,
        'seg': segments.map((s) => s.toJson()).toList(),
        'mins': mins.toJson(),
        'recovery': recovery,
        'sleep': sleep,
        'strain': strain,
        'hours': hours,
        'stress': stress,
        'sband': stressBand,
        'energy': energy,
        'sdnn': sdnn,
        'rmssd': rmssd,
        'rhr': rhr,
        'hrn': hrn,
        'hrmin': hrMin,
        'spo2': spo2,
        'lfhf': lfhf,
        'temp': temp,
        'tempCarried': tempCarried,
      };

  factory Night.fromJson(Map<String, dynamic> j) {
    double? d(String k) => (j[k] as num?)?.toDouble();
    return Night(
      date: j['date'] as String,
      startMs: (j['start'] as num).toInt(),
      endMs: (j['end'] as num).toInt(),
      segments: (j['seg'] as List).map((e) => SleepSegment.fromJson(Map<String, dynamic>.from(e))).toList(),
      mins: StageMinutes.fromJson(Map<String, dynamic>.from(j['mins'])),
      recovery: d('recovery'),
      sleep: d('sleep'),
      strain: d('strain'),
      hours: d('hours'),
      stress: d('stress'),
      stressBand: j['sband'] as String?,
      energy: d('energy'),
      sdnn: d('sdnn'),
      rmssd: d('rmssd'),
      rhr: d('rhr'),
      hrn: d('hrn'),
      hrMin: d('hrmin'),
      spo2: d('spo2'),
      lfhf: d('lfhf'),
      temp: d('temp'),
      tempCarried: j['tempCarried'] == true,
    );
  }
}
