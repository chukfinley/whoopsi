import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:path_provider/path_provider.dart';

import '../services/sensor_db_service.dart';

/// Root-free bulk import of historical sensor data into the local sensor DB.
///
/// Drop a CSV at the app's external files dir (adb push needs no root):
///   /sdcard/Android/data/com.openwhoop.open_whoop/files/whoop_import.csv
/// Columns (header optional, skipped if non-numeric first field):
///   timestamp_ms,heart_rate,rr1,rr2,rr3,spo2,accel_x,accel_y,accel_z,gyro
/// On launch it is parsed, inserted (dedup on timestamp via INSERT OR IGNORE),
/// then renamed to whoop_import.done so it never re-imports. Returns count.
Future<int> importHistoricalCsvIfPresent(SensorDbService db) async {
  try {
    Directory? dir;
    if (!kIsWeb && Platform.isAndroid) {
      dir = await getExternalStorageDirectory();
    }
    dir ??= await getApplicationDocumentsDirectory();
    final f = File('${dir.path}/whoop_import.csv');
    if (!await f.exists()) return 0;

    final lines = await f.readAsLines();
    var n = 0;
    var batch = <Map<String, dynamic>>[];
    for (final line in lines) {
      if (line.isEmpty) continue;
      final p = line.split(',');
      if (p.length < 2) continue;
      final ts = int.tryParse(p[0].trim());
      if (ts == null || ts < 1000000000000) continue; // require ms-epoch
      int? pi(int i) => i < p.length ? int.tryParse(p[i].trim()) : null;
      double? pd(int i) => i < p.length ? double.tryParse(p[i].trim()) : null;
      batch.add({
        'timestamp': ts,
        'heart_rate': pi(1),
        'rr1': pi(2),
        'rr2': pi(3),
        'rr3': pi(4),
        'spo2': pi(5),
        'accel_x': pd(6),
        'accel_y': pd(7),
        'accel_z': pd(8),
        'gyro': pd(9),
      });
      if (batch.length >= 2000) {
        await db.insertBatch(batch);
        n += batch.length;
        batch = <Map<String, dynamic>>[];
      }
    }
    if (batch.isNotEmpty) {
      await db.insertBatch(batch);
      n += batch.length;
    }
    await f.rename('${dir.path}/whoop_import.done');
    debugPrint('CSV import: $n records from ${f.path}');
    return n;
  } catch (e) {
    debugPrint('CSV import error: $e');
    return 0;
  }
}
