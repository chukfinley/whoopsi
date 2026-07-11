import 'package:flutter/material.dart';

/// Google Health (dark) design tokens.
///
/// Faithful clone of the real Google Health Android app: near-black surface,
/// rounded dark tiles, sparse accent colors, big light-weight numerals.
/// Used by the "Heute" + "Gesundheit" tabs and the dark detail screens.
class GHt {
  GHt._();

  // ---- surfaces ----
  /// App background — very dark, slightly warm neutral.
  static const bg = Color(0xFF0E0F11);
  /// Default metric tile / card surface.
  static const tile = Color(0xFF1C1D20);
  /// Slightly raised surface (pills, nav, day-nav circles).
  static const tile2 = Color(0xFF242528);
  /// Inset pill (e.g. "Keine Daten" label, weekday active dot).
  static const pill = Color(0xFF2A2C30);

  // ---- text ----
  static const text = Color(0xFFE8EAED);
  static const textDim = Color(0xFF9AA0A6);
  static const textFaint = Color(0xFF6B7075);

  // ---- accents (match GH metric underlines / icons) ----
  static const blue = Color(0xFF8AB4F8); // steps / primary
  static const teal = Color(0xFF35D0BA); // calories burned underline
  static const green = Color(0xFF66BB6A);
  static const purple = Color(0xFFB388FF); // sleep moon
  static const lilac = Color(0xFFC8A8FF);
  static const orange = Color(0xFFFFB74D); // strain / awake
  static const red = Color(0xFFEF5350);
  static const yellow = Color(0xFFFFD54F);

  // ---- sleep stages (dark hypnogram) ----
  static const stageAwake = Color(0xFFFFB74D);
  static const stageRem = Color(0xFF9FB4FF);
  static const stageLight = Color(0xFF6D8CF0);
  static const stageDeep = Color(0xFF3F4FB0);

  // ---- radii ----
  static const rTile = 22.0;
  static const rPill = 18.0;

  static const double gutter = 16.0;

  static Color stageColor(int stage) {
    switch (stage) {
      case 0:
        return stageAwake;
      case 1:
        return stageLight;
      case 2:
        return stageDeep;
      case 3:
        return stageRem;
      default:
        return textFaint;
    }
  }

  static const String stageNameDe = '';
  static String stageLabel(int stage) {
    switch (stage) {
      case 0:
        return 'Wach';
      case 1:
        return 'Leicht';
      case 2:
        return 'Tief';
      case 3:
        return 'REM';
      default:
        return '';
    }
  }

  // ---- value → accent color helpers (dark palette) ----
  /// Recovery / Tagesform color by score (0–100). null → faint.
  static Color recoveryColor(double? v) {
    if (v == null) return textFaint;
    if (v >= 66) return green;
    if (v >= 34) return yellow;
    return orange;
  }

  /// Strain color on the 0–21 scale (cool→warm by intensity).
  static Color strainColor(double? v) {
    if (v == null) return textFaint;
    if (v < 6) return teal;
    if (v < 10) return blue;
    if (v < 14) return purple;
    return orange;
  }

  /// Stress band color ('low' | 'medium' | 'high').
  static Color stressColor(String? band) {
    switch (band) {
      case 'high':
        return red;
      case 'medium':
        return yellow;
      default:
        return green;
    }
  }

  /// App-wide dark Material theme.
  static ThemeData theme() {
    return ThemeData(
      useMaterial3: true,
      brightness: Brightness.dark,
      scaffoldBackgroundColor: bg,
      colorScheme: const ColorScheme.dark(
        surface: bg,
        primary: blue,
        secondary: teal,
      ),
      fontFamily: 'Roboto',
      splashColor: Colors.white10,
      highlightColor: Colors.white10,
    );
  }
}
