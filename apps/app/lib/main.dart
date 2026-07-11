import 'dart:async';
import 'dart:io' show Platform;

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:sqflite_common_ffi/sqflite_ffi.dart';

import 'core/router.dart';
import 'theme/gh_theme.dart';
import 'data/csv_importer.dart';
import 'data/night_repository.dart';
import 'data/strap_provider.dart';
import 'services/ble_service.dart';
import 'services/sensor_db_service.dart';

void main() async {
  WidgetsFlutterBinding.ensureInitialized();

  // On desktop (Linux/Windows/macOS) sqflite needs the FFI backend.
  if (!kIsWeb && (Platform.isLinux || Platform.isWindows || Platform.isMacOS)) {
    sqfliteFfiInit();
    databaseFactory = databaseFactoryFfi;
  }

  // Local storage for raw sensor records (BLE → sqlite).
  final sensorDb = SensorDbService();
  await sensorDb.init();

  // BLE strap connection — writes raw records into [sensorDb], no cloud.
  final bleService = BleService();
  bleService.sensorDb = sensorDb;

  // One-shot bulk import of historical days (root-free, from app external dir).
  await importHistoricalCsvIfPresent(sensorDb);

  // On-device night repository: derives scored Nights from raw sensor data.
  final nightRepository = NightRepository(sensorDb);
  await nightRepository.init();

  // UI-facing strap wrapper; wires sync-complete → recompute.
  final strapProvider = StrapProvider(bleService, nightRepository);

  // Compute scores from whatever data already exists on launch.
  unawaited(nightRepository.recompute());

  runApp(OpenWhoopApp(
    sensorDb: sensorDb,
    bleService: bleService,
    nightRepository: nightRepository,
    strapProvider: strapProvider,
  ));
}

class OpenWhoopApp extends StatelessWidget {
  final SensorDbService sensorDb;
  final BleService bleService;
  final NightRepository nightRepository;
  final StrapProvider strapProvider;

  const OpenWhoopApp({
    super.key,
    required this.sensorDb,
    required this.bleService,
    required this.nightRepository,
    required this.strapProvider,
  });

  @override
  Widget build(BuildContext context) {
    return MultiProvider(
      providers: [
        ChangeNotifierProvider.value(value: sensorDb),
        ChangeNotifierProvider.value(value: bleService),
        ChangeNotifierProvider.value(value: nightRepository),
        ChangeNotifierProvider.value(value: strapProvider),
      ],
      child: MaterialApp(
        title: 'Open Whoop',
        debugShowCheckedModeBanner: false,
        theme: GHt.theme(),
        home: const AppRoot(),
      ),
    );
  }
}
