import 'dart:async';

import 'package:flutter/foundation.dart';

import 'package:open_whoop/data/night_repository.dart';
import 'package:open_whoop/services/ble_service.dart';

/// Thin UI-facing wrapper around [BleService] for the offline app.
///
/// Exposes connect / sync / live status, and wires the BLE sync-complete
/// callback to [NightRepository.recompute] so freshly-synced raw data is turned
/// into scored [Night]s automatically. Auto-syncs every 30 min. No cloud.
class StrapProvider extends ChangeNotifier {
  StrapProvider(this._ble, this._nights) {
    _ble.addListener(_onBleChanged);
    _ble.onSyncComplete = () {
      // Raw data just landed in sqlite — derive the nightly scores.
      _nights.recompute();
    };
    // Background auto-sync: every 30 min, pull just the new data (incremental).
    _autoSyncTimer = Timer.periodic(const Duration(minutes: 30), (_) {
      if (_ble.connected && !_ble.syncingHistory) {
        _ble.unifiedSync();
      }
    });
  }

  final BleService _ble;
  final NightRepository _nights;
  Timer? _autoSyncTimer;

  // --- Pass-through status -----------------------------------------------------
  bool get connected => _ble.connected;
  String get status => _ble.status;
  String get syncStatus => _ble.syncStatus;
  SyncPhase get syncPhase => _ble.syncPhase;
  String get syncPhaseMessage => _ble.syncPhaseMessage;
  bool get syncing => _ble.syncingHistory;
  int get heartRate => _ble.heartRate;
  bool get isHrLive => _ble.isHrLive;
  int get batteryLevel => _ble.batteryLevel;
  bool get isCharging => _ble.isCharging;
  String get deviceName => _ble.deviceName;
  String get deviceSerial => _ble.deviceSerial;
  String get firmwareInfo => _ble.firmwareInfo;
  int get syncedPackets => _ble.syncedPackets;
  int get syncNewRecords => _ble.syncNewRecords;
  int get dataRangeStart => _ble.dataRangeStart; // strap trim cursor (oldest unconsumed)
  int get dataRangeEnd => _ble.dataRangeEnd; // strap write head (newest)
  int get syncMaxTimestamp => _ble.syncMaxTimestamp; // newest record seen this sync
  int get syncMinTimestamp => _ble.syncMinTimestamp;
  String get syncDateRange => _ble.syncDateRange;
  DateTime? get lastConnectedTime => _ble.lastConnectedTime;

  /// Underlying service, if a screen needs richer access.
  BleService get ble => _ble;

  // --- Actions -----------------------------------------------------------------

  /// Connect to a bonded Whoop strap. Auto-runs a sync on connect.
  Future<void> connect() => _ble.connect();

  void disconnect() => _ble.disconnect();

  /// Pull new sensor data from the strap, then recompute nights.
  /// (BleService.unifiedSync fires [onSyncComplete] which triggers recompute.)
  Future<void> sync({bool full = false}) => _ble.unifiedSync(full: full);

  void _onBleChanged() => notifyListeners();

  @override
  void dispose() {
    _autoSyncTimer?.cancel();
    _ble.removeListener(_onBleChanged);
    _ble.onSyncComplete = null;
    super.dispose();
  }
}
