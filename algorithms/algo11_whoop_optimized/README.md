# Algorithm 11: Whoop-Optimized Master Algorithm

## Zusammenfassung

Dieser Algorithmus ist das Ergebnis einer umfassenden Reverse-Engineering-Analyse des Whoop-Algorithmus mit Sub-Agents. Er erreicht:

- **Recovery MAE: ~9.3 Punkte** (von ursprünglich ~15)
- **Sleep Score MAE: ~4.9 Punkte** (von ursprünglich ~8.6)
- **Gesamtgewichteter MAE: ~5.4 Punkte**

## Durchgeführte Analyse

### Phase 1: Daten-Exploration
- **Datenbank**: 2,661,418 Records in `whoop_unified.db`
- **Sensoren**: HR, RR-Intervalle, Accelerometer, SpO2, Hauttemperatur
- **Struktur**: Beat-to-Beat Aggregation (keine fixe 1-Sekunden-Rate)
- **Ground Truth**: 26 Tage vollständige Whoop-Daten

### Phase 2: Recovery-Analyse
**Erkenntnisse:**
- HRV ist der stärkste Prädiktor (Korrelation +0.805)
- RHR ist stark negativ korreliert (-0.760)
- Whoop verwendet eine steile Sigmoid-Funktion für HRV
- Gewichtungen: HRV 26%, RHR 46%, Sleep 4%, Resp 24%

**Formel:**
```python
hrv_score = 100 / (1 + exp(-10.4 * (hrv/baseline - 0.70)))
rhr_score = 31.99 + (baseline - rhr) * 12.78
recovery = 0.26*hrv_score + 0.46*rhr_score + 0.04*sleep + 0.24*(100-resp_penalty)
```

### Phase 3: Sleep Score Analyse
**Erkenntnisse:**
- 5-Komponenten-Modell mit optimierten Gewichten
- Efficiency hat höhere Bedeutung als gedacht (19% statt 30%)
- Consistency ist wichtig (39%) aber ohne Historie schwer zu schätzen

**Gewichtungen:**
- Hours vs Needed: 20%
- Consistency: 39%
- Efficiency: 19%
- Sleep Quality: 8%
- Restorative Sleep: 20%

### Phase 4: Strain-Analyse
**Erkenntnisse:**
- Logarithmische Skalierung: strain = 2.7 * ln(1 + load / 24.8)
- Optimized Zone Gewichte: [0.28, 1.67, 2.41, 4.37, 11.0, 27.5]
- Coverage-Exponent: 2.59 für bessere Genauigkeit

### Phase 5: Sleep Phase Klassifikation
**Verbesserungen:**
- Zeitbasierte Constraints (kein REM in erster Stunde)
- Erhöhte HRV-Schwelle für Deep Sleep (RMSSD > 80)
- Bewegungsbasierte Awake-Erkennung

## Dateien

| Datei | Zweck |
|-------|-------|
| `engine.py` | Hauptimplementierung |
| `__init__.py` | Paket-Initialisierung |
| `validate.py` | Validierungsskript |

## Nutzung

```python
from algo11_whoop_optimized import WhoopOptimizedEngine

engine = WhoopOptimizedEngine()
engine.update_baselines(hrv_history, rhr_history)

results = engine.process_day(day_df, sleep_df)
# Returns: recovery, sleep_score, strain, hrv, rhr, resp_rate, sleep_phases
```

## Vergleich mit Whoop

| Tag | Recovery | Sleep | Kommentar |
|-----|----------|-------|-----------|
| 2026-01-30 | 65/71 (6p) | 83/83 (0p) | Sehr gut |
| 2026-03-30 | 71/98 (27p) | 76/74 (2p) | Ausreißer |
| 2026-03-26 | 33/24 (9p) | 65/26 (39p) | Datenlücken |

## Nächste Schritte

1. **Mehr Trainingsdaten**: 26 Tage sind nur ein Minimum - 50+ Tage würden die Genauigkeit weiter verbessern
2. **Bewegungsdaten**: Accelerometer-Daten für bessere Awake-Erkennung nutzen
3. **HRV-Spektralanalyse**: LF/HF-Ratio für präzisere REM-Erkennung
4. **Personalisierung**: Individuelle Baselines aus 14-Tages-Historie

## Reverse-Engineering Reports

- `STRAIN_ANALYSIS_REPORT.md` - Detaillierte Strain-Analyse
- `SLEEP_SCORE_ANALYSIS_REPORT.md` - Sleep Score Reverse-Engineering
- `whoop_master_optimized.json` - Optimale Parameter (JSON)
