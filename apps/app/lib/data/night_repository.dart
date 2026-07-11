import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:sqflite/sqflite.dart';

import 'package:open_whoop/engine/night_builder.dart';
import 'package:open_whoop/engine/sleep_model.dart';
import 'package:open_whoop/models/night.dart';
import 'package:open_whoop/models/sensor_record.dart';
import 'package:open_whoop/services/sensor_db_service.dart';

/// Owns the computed [Night] results for the fully-offline app.
///
/// Pipeline: raw sensor_data (via [SensorDbService]) → split into nightly sleep
/// sessions → [NightBuilder.build] per session (chronological, so history
/// accumulates and the scores "learn") → persisted to a local `nights` table.
///
/// The UI reads [nights] / [latest]; [recompute] is called on app start and
/// after every BLE sync completes.
class NightRepository extends ChangeNotifier {
  NightRepository(this._sensorDb, {this.userAge = 30});

  final SensorDbService _sensorDb;
  final int userAge;

  Database? _db;

  /// Computed nights, oldest → newest.
  List<Night> _nights = [];
  List<Night> get nights => List.unmodifiable(_nights);

  /// Most recent computed night, or null on a fresh install.
  Night? get latest => _nights.isEmpty ? null : _nights.last;

  bool _computing = false;
  bool get computing => _computing;

  String _status = '';
  String get status => _status;

  // --- Tuning constants for sleep-session detection ---------------------------

  /// A gap larger than this between consecutive records ends a session.
  static const int _sessionGapMs = 3 * 60 * 60 * 1000; // 3h

  /// Minimum span (last - first record) for a run to count as a "night".
  static const int _minSessionMs = 90 * 60 * 1000; // 1.5h

  /// Minimum number of raw records for a run to be worth scoring.
  static const int _minSessionRecords = 30;

  // ---------------------------------------------------------------------------

  /// Open the local store and load any previously-computed nights.
  Future<void> init() async {
    final dir = await getApplicationSupportDirectory();
    final dbPath = p.join(dir.path, 'nights.db');
    _db = await openDatabase(
      dbPath,
      version: 1,
      onCreate: (db, version) async {
        await db.execute('''
          CREATE TABLE nights (
            date TEXT PRIMARY KEY,
            start_ms INTEGER NOT NULL,
            json TEXT NOT NULL
          )
        ''');
      },
    );
    await _loadCached();
  }

  Future<void> _loadCached() async {
    final db = _db;
    if (db == null) return;
    final rows = await db.query('nights', orderBy: 'start_ms ASC');
    _nights = rows
        .map((r) {
          try {
            return Night.fromJson(
                jsonDecode(r['json'] as String) as Map<String, dynamic>);
          } catch (_) {
            return null;
          }
        })
        .whereType<Night>()
        .toList();
    notifyListeners();
  }

  /// Recompute every night from scratch off the raw sensor DB.
  ///
  /// Full recompute (rather than incremental) keeps history accumulation
  /// deterministic and is cheap relative to a BLE sync. Builds chronologically
  /// so each [NightBuilder.build] sees all prior nights as history.
  Future<void> recompute() async {
    if (_computing) return;
    _computing = true;
    _status = 'Computing scores...';
    notifyListeners();

    try {
      // Load the on-device ML sleep model once (no-op if already loaded / no
      // asset). NightBuilder picks it up via SleepModel.instance.
      await SleepModel.load();

      final oldest = await _sensorDb.oldestTimestamp;
      final newest = await _sensorDb.newestTimestamp;
      if (oldest == null || newest == null) {
        _status = 'No sensor data yet';
        return;
      }

      // Process ONE local "sleep day" at a time (noon→noon, so a night that
      // crosses midnight stays together). Only that window's records are ever in
      // memory — essential for large imports (millions of rows would OOM if
      // loaded at once). Per window we take the most viable sleep session.
      const dayMs = 24 * 60 * 60 * 1000;
      DateTime noonBefore(int ms) {
        final d = DateTime.fromMillisecondsSinceEpoch(ms);
        var noon = DateTime(d.year, d.month, d.day, 12);
        if (d.hour < 12) noon = noon.subtract(const Duration(days: 1));
        return noon;
      }

      final built = <Night>[];
      // 24h-wide windows stepped every 12h (overlapping). A sleep bout at ANY
      // time of day (incl. a day-sleeper's 05:27→15:19, which a noon-anchored
      // window would split) falls fully inside at least one window; dedupe-by-date
      // keeps the un-split copy with the most sleep.
      var winStart = noonBefore(oldest).millisecondsSinceEpoch;
      var processed = 0;
      while (winStart < newest) {
        final winEnd = winStart + dayMs;
        final rows = await _sensorDb.getRange(winStart, winEnd);
        winStart += dayMs ~/ 2; // step 12h
        processed++;
        if (processed % 10 == 0) {
          _status = 'Computing scores… (${built.length} nights)';
          notifyListeners();
        }
        if (rows.isEmpty) continue;

        final records =
            rows.map((r) => SensorRecord.fromDb(r)).toList(growable: false);
        if (records.length < _minSessionRecords) continue;
        // Pass the WHOLE window — NightBuilder finds the sleep bout inside it
        // (no pre-splitting, which on continuous 24/7 data wrongly spanned the
        // entire window).
        try {
          final night = NightBuilder.build(records, built, userAge: userAge);
          built.add(night);
        } catch (e) {
          debugPrint('NightRepository: build failed for window '
              '${DateTime.fromMillisecondsSinceEpoch(records.first.timestamp)}: $e');
        }
      }

      // Dedupe by calendar date (a sleep bout can land in either noon-window):
      // keep the entry with the most time asleep. Drop non-nights (too little
      // sleep). Then sort chronologically.
      final byDate = <String, Night>{};
      for (final n in built) {
        if (n.mins.asleep < 180) continue; // < 3h asleep → not a real night
        final ex = byDate[n.date];
        if (ex == null || n.mins.asleep > ex.mins.asleep) byDate[n.date] = n;
      }
      final deduped = byDate.values.toList()
        ..sort((a, b) => a.startMs.compareTo(b.startMs));

      await _persist(deduped);
      _nights = deduped;
      _status = deduped.isEmpty
          ? 'No complete nights yet'
          : '${deduped.length} night(s) computed';
    } catch (e) {
      _status = 'Compute error: $e';
      debugPrint('NightRepository.recompute error: $e');
    } finally {
      _computing = false;
      notifyListeners();
    }
  }

  /// Group records into sleep sessions: a new session starts whenever the gap
  /// to the previous record exceeds [_sessionGapMs]. Sessions too short or too
  /// sparse to be a real night are dropped.
  List<List<SensorRecord>> _splitSessions(List<SensorRecord> records) {
    final sessions = <List<SensorRecord>>[];
    var current = <SensorRecord>[];
    int? prevTs;

    for (final r in records) {
      if (prevTs != null && (r.timestamp - prevTs) > _sessionGapMs) {
        if (_isViable(current)) sessions.add(current);
        current = <SensorRecord>[];
      }
      current.add(r);
      prevTs = r.timestamp;
    }
    if (_isViable(current)) sessions.add(current);
    return sessions;
  }

  bool _isViable(List<SensorRecord> run) {
    if (run.length < _minSessionRecords) return false;
    final span = run.last.timestamp - run.first.timestamp;
    return span >= _minSessionMs;
  }

  Future<void> _persist(List<Night> built) async {
    final db = _db;
    if (db == null) return;
    final batch = db.batch();
    batch.delete('nights');
    for (final n in built) {
      batch.insert(
        'nights',
        {
          'date': n.date,
          'start_ms': n.startMs,
          'json': jsonEncode(n.toJson()),
        },
        conflictAlgorithm: ConflictAlgorithm.replace,
      );
    }
    await batch.commit(noResult: true);
  }
}
