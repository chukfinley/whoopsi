import 'package:flutter/material.dart';

/// Bevel-style design tokens — light premium theme.
/// Mirrors the CSS :root vars from bevel_re/raw_dashboard.py.
class BevelColors {
  static const bg = Color(0xFFEEF1F5);
  static const card = Color(0xFFFFFFFF);
  static const bd = Color(0xFFE7EAEF);
  static const mut = Color(0xFF8A93A0);
  static const mut2 = Color(0xFFAAB2BD);
  static const txt = Color(0xFF1D2530);
  static const ink = Color(0xFF1D2530);

  static const green = Color(0xFF74C947);
  static const green2 = Color(0xFF5FB83D);
  static const lime = Color(0xFFA8D84A);
  static const gold = Color(0xFFF0B53C);
  static const orange = Color(0xFFEF8B3C);
  static const red = Color(0xFFE8604C);

  static const blue = Color(0xFF6D7CF0);
  static const violet = Color(0xFF9B8CF0);
  static const cyan = Color(0xFF46C6C9);

  // sleep stages
  static const awake = Color(0xFFF0934A);
  static const rem = Color(0xFF8AA0EE);
  static const core = Color(0xFF6D8CF0);
  static const deep = Color(0xFF3F4FB0);

  // generic ring track
  static const track = Color(0xFFE7EAEF);

  // dark sleep screen
  static const darkBg = Color(0xFF0C111B);
  static const darkCard = Color(0xFF151C28);
  static const darkLine = Color(0xFF243040);
  static const darkText = Color(0xFFEEF3F9);
  static const darkMut = Color(0xFF8493A6);
  static const darkPill = Color(0xFF1A2230);
}

class BevelShadows {
  /// Soft card shadow: 0 6px 20px rgba(40,55,80,.08), 0 1px 3px rgba(40,55,80,.06)
  static const card = <BoxShadow>[
    BoxShadow(
      color: Color(0x14283750), // rgba(40,55,80,.08)
      blurRadius: 20,
      offset: Offset(0, 6),
    ),
    BoxShadow(
      color: Color(0x0F283750), // rgba(40,55,80,.06)
      blurRadius: 3,
      offset: Offset(0, 1),
    ),
  ];

  /// Glossy raised ring shadow.
  static const glossy = <BoxShadow>[
    BoxShadow(
      color: Color(0x2E283750), // rgba(40,55,80,.18)
      blurRadius: 34,
      offset: Offset(0, 14),
    ),
    BoxShadow(
      color: Color(0x1A283750), // rgba(40,55,80,.10)
      blurRadius: 8,
      offset: Offset(0, 3),
    ),
  ];
}

class BevelRadii {
  static const card = 20.0;
  static const hcard = 18.0;
  static const mcard = 16.0;
}

/// Hero gradient backdrops (evoke Bevel's landscape photos), fade to bg at base.
class BevelGradients {
  static const strain = LinearGradient(
    begin: Alignment.topCenter,
    end: Alignment.bottomCenter,
    colors: [Color(0xFFB9D0E6), Color(0xFFD8D2DD), Color(0xFFF3DDCA), BevelColors.bg],
    stops: [0.0, 0.42, 0.80, 1.0],
  );
  static const recovery = LinearGradient(
    begin: Alignment.topCenter,
    end: Alignment.bottomCenter,
    colors: [Color(0xFFBCD6E2), Color(0xFFCFE3DD), Color(0xFFDFEEDE), BevelColors.bg],
    stops: [0.0, 0.45, 0.80, 1.0],
  );
  static const energy = LinearGradient(
    begin: Alignment.topCenter,
    end: Alignment.bottomCenter,
    colors: [Color(0xFFCFECCD), Color(0xFFDDEECF), Color(0xFFEEF3E8), BevelColors.bg],
    stops: [0.0, 0.50, 0.82, 1.0],
  );
  static const bio = LinearGradient(
    begin: Alignment.topCenter,
    end: Alignment.bottomCenter,
    colors: [Color(0xFFD2ECE0), Color(0xFFE2F0E6), Color(0xFFEEF4EE), BevelColors.bg],
    stops: [0.0, 0.50, 0.82, 1.0],
  );
}

class BevelText {
  static const TextStyle title = TextStyle(
    fontSize: 21, fontWeight: FontWeight.w800, color: BevelColors.txt);
  static const TextStyle section = TextStyle(
    fontSize: 19, fontWeight: FontWeight.w800, color: BevelColors.txt);
  static const TextStyle muted = TextStyle(fontSize: 13, color: BevelColors.mut);
  static const TextStyle body = TextStyle(
    fontSize: 14, color: BevelColors.txt, height: 1.5);
}

// ---- helper color functions (mirror recCol / sleepCol / stress dial) ----

Color recoveryColor(double? v) {
  if (v == null) return BevelColors.mut2;
  if (v >= 66) return BevelColors.green2;
  if (v >= 34) return BevelColors.lime;
  return BevelColors.gold;
}

Color sleepColor(double? v) {
  if (v == null) return BevelColors.mut2;
  if (v >= 66) return BevelColors.blue;
  return BevelColors.violet;
}

/// Color for a strain value on the 0–21 scale (cool→warm by intensity).
/// <6 cyan · 6–10 blue · 10–14 indigo · ≥14 violet.
Color strainColor(double? v) {
  if (v == null) return BevelColors.mut2;
  if (v < 6) return BevelColors.cyan;
  if (v < 10) return BevelColors.blue;
  if (v < 14) return BevelColors.deep; // strong indigo
  return BevelColors.violet;
}

/// Dial color for stress band ('low'|'medium'|'high').
Color stressColor(String? band) {
  switch (band) {
    case 'high':
      return BevelColors.red;
    case 'medium':
      return BevelColors.gold;
    default:
      return BevelColors.green2;
  }
}

/// Color for a sleep stage 0..3 (light theme).
Color stageColor(int stage) {
  switch (stage) {
    case 0:
      return BevelColors.awake;
    case 1:
      return BevelColors.core;
    case 2:
      return BevelColors.deep;
    case 3:
      return BevelColors.rem;
    default:
      return BevelColors.mut2;
  }
}

// ---- formatting helpers (mirror f / hms / hm / fmtClock) ----

/// Number → fixed decimals, null → em-dash.
String fmt(num? v, [int d = 0]) => v == null ? '—' : v.toDouble().toStringAsFixed(d);

/// minutes → H:MM:SS
String hms(double mins) {
  final s = (mins * 60).round();
  final h = s ~/ 3600;
  final m = (s % 3600) ~/ 60;
  final sec = s % 60;
  return '$h:${m.toString().padLeft(2, '0')}:${sec.toString().padLeft(2, '0')}';
}

/// minutes → "Hh Mm"
String hm(double mins) => '${(mins ~/ 60)}h ${(mins % 60).round()}m';

/// epoch ms → "h:MM AM/PM" in the device's local time.
/// Uses the real device timezone (handles DST: CET in winter, CEST in summer)
/// instead of a hardcoded UTC+1 offset, so it matches the phone clock year-round.
String fmtClock(int epochMs) {
  final dt = DateTime.fromMillisecondsSinceEpoch(epochMs, isUtc: true).toLocal();
  var h = dt.hour;
  final m = dt.minute;
  final ap = (h % 24) >= 12 ? 'PM' : 'AM';
  final hh = (h % 12) == 0 ? 12 : h % 12;
  return '$hh:${m.toString().padLeft(2, '0')} $ap';
}

/// 'YYYY-MM-DD' → "M/D/YY"
String shortDate(String ds) {
  final p = ds.split('-');
  if (p.length != 3) return ds;
  final y = p[0].substring(2);
  return '${int.parse(p[1])}/${int.parse(p[2])}/$y';
}

const _months = [
  'January', 'February', 'March', 'April', 'May', 'June',
  'July', 'August', 'September', 'October', 'November', 'December'
];

/// 'YYYY-MM-DD' → "Today, Month D"
String todayDate(String ds) {
  final p = ds.split('-');
  if (p.length != 3) return ds;
  return 'Today, ${_months[int.parse(p[1]) - 1]} ${int.parse(p[2])}';
}

/// 'YYYY-MM-DD' → "Month D, YYYY"
String longDate(String ds) {
  final p = ds.split('-');
  if (p.length != 3) return ds;
  return '${_months[int.parse(p[1]) - 1]} ${int.parse(p[2])}, ${p[0]}';
}
