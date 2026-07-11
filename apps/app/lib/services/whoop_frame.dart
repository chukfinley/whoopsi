import 'dart:typed_data';

/// WHOOP BLE framing helpers — Dart port of the proven Python `whoop_frame.py`
/// (verified on real WHOOP 4.0 + 5.0/MG hardware). Covers the puffin (WHOOP 5.0)
/// envelope used by the historical-offload state machine: frame reassembly,
/// CRC verification, HISTORY_END trim-cursor extraction, ack building, and
/// type-47 v18 record classification.
///
/// WHOOP 5.0 ("puffin") envelope:
///   [0xAA][0x01][declLen u16 LE][header u16][crc16 u16 LE][type][seq][cmd][data…][crc32 LE]
///   total on wire = declLen + 8 ; inner record starts at offset 8.
class WhoopFrame {
  WhoopFrame._();

  // --- packet / metadata enums (wire byte at the inner-record start, offset 8 on 5.0) ---
  static const int packetHistoricalData = 47; // HISTORICAL_DATA
  static const int packetEvent = 48; // EVENT
  static const int packetMetadata = 49; // METADATA
  static const int packetConsole = 50; // CONSOLE_LOGS

  static const int metaHistoryStart = 1;
  static const int metaHistoryEnd = 2;
  static const int metaHistoryComplete = 3;

  // --- command numbers (shared across families) ---
  static const int cmdSendHistoricalData = 22; // 0x16
  static const int cmdHistoricalDataResult = 23; // 0x17

  // --- WHOOP 5.0 puffin offsets (verified on real hardware) ---
  static const int whoop5InnerOff = 8; // inner record type byte
  static const int whoop5HistVerOff = 9; // historical record version byte
  static const int whoop5MetaTypeOff = 10; // meta_type byte
  static const int whoop5MetaTrimOff = 21; // trim cursor (8-byte end_data start)
  static const int whoop5EndDataLen = 8;

  /// Static WHOOP 5.0 CLIENT_HELLO frame — written verbatim to fd4b0002 to open
  /// the puffin session (a fully-formed type-35 COMMAND with valid CRC16+CRC32).
  static final Uint8List clientHello = Uint8List.fromList([
    0xAA, 0x01, 0x08, 0x00, 0x00, 0x01, 0xE6, 0x71,
    0x23, 0x01, 0x91, 0x01, 0x36, 0x3E, 0x5C, 0x8D,
  ]);

  static int crc16Modbus(List<int> data) {
    var crc = 0xFFFF;
    for (final b in data) {
      crc ^= b & 0xFF;
      for (var i = 0; i < 8; i++) {
        crc = (crc & 1) != 0 ? (crc >> 1) ^ 0xA001 : crc >> 1;
      }
    }
    return crc & 0xFFFF;
  }

  static int crc32(List<int> data) {
    var crc = 0xFFFFFFFF;
    for (final b in data) {
      crc ^= b & 0xFF;
      for (var i = 0; i < 8; i++) {
        crc = (crc & 1) != 0 ? (crc >> 1) ^ 0xEDB88320 : crc >> 1;
      }
    }
    return (crc ^ 0xFFFFFFFF) & 0xFFFFFFFF;
  }

  /// True if a WHOOP 5.0 frame's declared length, CRC16 header and CRC32 trailer
  /// all check out. The ack must only echo a genuine, intact HISTORY_END — CRC is
  /// the protocol's only integrity check.
  static bool verifyWhoop5Frame(List<int> frame) {
    if (frame.length < 12 || frame[0] != 0xAA) return false;
    final decl = frame[2] | (frame[3] << 8);
    final total = decl + 8;
    if (total != frame.length) return false;
    if (crc16Modbus(frame.sublist(0, 6)) != (frame[6] | (frame[7] << 8))) {
      return false;
    }
    final inner = frame.sublist(8, total - 4);
    final wire = frame[total - 4] |
        (frame[total - 3] << 8) |
        (frame[total - 2] << 16) |
        (frame[total - 1] << 24);
    return crc32(inner) == (wire & 0xFFFFFFFF);
  }

  /// Inner type byte (offset 8 on puffin), or null if the frame is too short.
  static int? innerType(List<int> frame) =>
      frame.length > whoop5InnerOff ? frame[whoop5InnerOff] : null;

  /// meta_type byte for a METADATA (49) frame, else null.
  static int? metaType(List<int> frame) {
    if (frame.length > whoop5MetaTypeOff &&
        frame[whoop5InnerOff] == packetMetadata) {
      return frame[whoop5MetaTypeOff];
    }
    return null;
  }

  /// If `frame` is a CRC-valid WHOOP 5.0 METADATA HISTORY_END, return its 8-byte
  /// end_data (trim u32 + next u32 at offset 21) to echo in the ack; else null.
  static Uint8List? historyEndData(List<int> frame) {
    if (frame.length < whoop5MetaTrimOff + whoop5EndDataLen) return null;
    if (frame[whoop5InnerOff] != packetMetadata) return null;
    if (frame[whoop5MetaTypeOff] != metaHistoryEnd) return null;
    if (!verifyWhoop5Frame(frame)) return null;
    return Uint8List.fromList(
        frame.sublist(whoop5MetaTrimOff, whoop5MetaTrimOff + whoop5EndDataLen));
  }
}

/// Family-aware frame reassembler (puffin): BLE delivers MTU-sized fragments;
/// this accumulates bytes, finds the 0xAA SOF, reads the declared length and emits
/// complete frames once enough bytes are present. One instance per notify channel
/// so channels don't interleave. Port of Framing.swift `Reassembler` (puffin only).
class WhoopReassembler {
  final List<int> _buf = [];

  /// Total on-wire length of the frame at the front of the buffer, or null if
  /// not yet known. Puffin: declaredLength (u16 LE @ [2:4]) + 8.
  int? _totalLen() {
    if (_buf.length < 4) return null;
    final declared = _buf[2] | (_buf[3] << 8);
    return declared + 8;
  }

  /// Add a notification's bytes; return any complete frames now available.
  List<Uint8List> feed(List<int> data) {
    _buf.addAll(data);
    final out = <Uint8List>[];
    while (true) {
      // Resync to the next SOF if the buffer doesn't start on one.
      final sof = _buf.indexOf(0xAA);
      if (sof == -1) {
        _buf.clear();
        break;
      }
      if (sof > 0) {
        _buf.removeRange(0, sof);
      }
      final total = _totalLen();
      if (total == null) break;
      // Guard against an absurd length from a corrupt SOF before waiting for
      // more bytes — so a bad length can't stall the buffer forever.
      if (total <= 0 || total > 4096) {
        _buf.removeRange(0, 1);
        continue;
      }
      if (_buf.length < total) break;
      out.add(Uint8List.fromList(_buf.sublist(0, total)));
      _buf.removeRange(0, total);
    }
    return out;
  }

  void reset() => _buf.clear();
}
