# Warum das Zepp-Ergebnis auf Whoop-Daten (noch) schlecht ist — Stammfassung

Stand 2026-08-23. Alle Zahlen aus dem Lauf des **echten** arm64-Binaries
(`libdataProcess.so`) unter qemu, 76 Nächte mit Whoop-Ground-Truth.

## Wo wir stehen

| Methode | 4-Stage-Acc | κ | Deep-Recall | Awake-Recall | REM-Recall | Light-Recall |
|---|---:|---:|---:|---:|---:|---:|
| Zepp `hr_stage` | 52.7% | 0.196 | 0% | 0% | 48% | 86% |
| Zepp `full` | 49.8% | — | 3% | 0% | 0% | 99% |
| unser algo12 | 76.9% | — | 86% | 74% | 77% | 74% |

Majority-Class (immer „Light") liegt bei ~48%. Heißt: Zepp landet knapp über
raten. Light trifft es, Deep und Awake sagt es faktisch **nie** voraus, REM
halb. Das ist der „teilweise scheiße"-Teil, und er ist real.

## Was der Algo tatsächlich macht (nicht Vermutung — beobachtet)

`HeartRateClass::sleep_stage` bekommt pro Nacht einen **Vektor mit 1 HR-Wert pro
Minute** plus eine Activity-Spalte. Daraus baut er Varianz-Fenster (Mittelwert,
Std) und leitet Deep/Light/REM aus dem **Muster der HR** ab. Der `algo`-Record
hat außerdem zwei Bytes, die ein echtes Zepp-Armband füllt: `deepProb` (Byte 5)
und `remProb` (Byte 6) — vom Band per PPG/HRV vorberechnet. Wir füllen die mit 0.

Wichtiger Test, der die Ursache zeigt: auf **synthetischer, sauberer** HR (glatte
Sinus-Kurve mit klaren Dips) liefert `sleep_stage` sehr wohl Deep UND REM aus
reiner HR — ohne Prob-Bytes. Auf **echter Whoop-HR** kollabiert es zu Light/REM.

Der Unterschied ist also nicht „der Algo kann's nicht", sondern **die Eingabe**.

## Wo das Problem wirklich liegt (nach Hebelwirkung sortiert)

**1. Wir fahren den Algo im „Dumm-Band-Modus".**
Zepps eigene Uhren (GTR/GTS/T-Rex …) rechnen Deep/REM-Wahrscheinlichkeiten schon
**auf dem Band** aus PPG + Beat-to-Beat-HRV und schicken sie als Byte 5/6 mit.
Der Phone-Algo glättet/gated die dann nur noch. Wir schicken 0 → der Algo muss
Deep/REM allein aus 1 HR-Wert/Minute raten. Und ein einzelner HR-Wert pro Minute
trägt fast keine Information über Deep vs. REM — dafür braucht man HRV
(Schlag-zu-Schlag-Variabilität). Deshalb 0% Deep, 0% Awake.
Das ist der Kern: **nicht das fehlende Original-Band, sondern das fehlende
HRV-/Prob-Signal, das jedes Band mitliefert.**

Dein Einwand stimmt trotzdem: der Phone-Algo ist band-agnostisch. Aber „diverse
Bänder" heißt bei Zepp praktisch *alle liefern Prob-Bytes oder saubere,
lückenlose HR*. Wir liefern weder das eine noch das andere sauber — daher der
Absturz. Es ist ein Eingabe-Problem, kein Prinzip-Problem.

**2. Unsere HR-Eingabe ist löchrig und verrauscht.**
In der Beispielnacht: nur **549 von 1440** Minuten mit gültiger HR (Rest 254 =
fehlt). Zepps Band liefert quasi lückenlose Minuten-HR. Lücken + Rauschen killen
genau die Varianz-Fenster, aus denen Deep abgeleitet wird → alles sieht aus wie
Light.

**3. Activity-Encoding passt nicht.**
Der `full`-Pfad erkennt zuerst das Schlaf-Fenster über HR + Activity. Zepp
erwartet die Accel-Activity-Counts **seiner** Bänder in einer bestimmten Skala.
Wir approximieren aus Whoop-Gyro/Accel. Zu hohe Werte → „nie Schlaf erkannt" →
Fenster leer → Ausgabe leer/Light. Wir mussten Activity mit 0.1 runterskalieren,
damit überhaupt was staged. Das ist ein Kalibrier-Problem, kein Algo-Problem.

**4. Baseline-Normalisierung läuft auf falscher Verteilung.**
`processData` normalisiert HR gegen eine Tages-Baseline. Wenn unsere
HR-Verteilung (Skala, Ruhe-HR, Streuung) nicht der ähnelt, die Zepp erwartet,
trennen die normalisierten Features die Stufen nicht.

## Was man konkret verbessern/ändern kann

Nach erwartetem Gewinn:

**A) Deep-/REM-Prob-Bytes aus Whoop-HRV selbst berechnen und einspeisen.**
Das ist der große Hebel. Wir haben in der unified DB **echte Beat-to-Beat-RR-
Intervalle** (~15-20k Schläge/Nacht) — genau das Gold-Signal, das Zepps Band
zur Prob-Berechnung nutzt und das unser algo12 schon verwendet. Plan: pro Minute
RMSSD/HRV rechnen → daraus deepProb (hohe HRV + niedrige, stabile HR = Deep) und
remProb (HR-Variabilitäts-Muster) ableiten → in Byte 5/6 füllen → den Algo im
„Smart-Band-Modus" fahren. Damit testen wir Hypothese A direkt: Deep/REM sollten
auftauchen, Acc sollte deutlich steigen. **Das macht den Vergleich erst fair.**

**B) Activity sauber kalibrieren** (Skala an Zepps Erwartung anpassen, pro Nacht
normieren) → `full`-Pfad-Fenstererkennung stabil → bessere Onset/Offset.

**C) HR lückenfüllen + leicht glätten** (Interpolation über 254-Lücken, volle
Tages-HR für die Baseline) → Varianz-Features für Deep funktionieren wieder.

**D) Band-Typ setzen** (`setBandType`) — kleiner Effekt, andere Schwellen.

## Ehrliche Decke

Selbst mit A-C wird der Phone-Algo unser algo12 (76.9%) vermutlich nicht
schlagen: er ist ein festes Heuristik-/Glättungs-Modul, algo12 ist direkt auf
Whoop↔GT trainiert. Aber „52% / knapp über raten" → „anständig, mit echtem
Deep/REM" ist machbar. Und strategisch sauber: entweder Zepp als **Baustein**
nutzen (unsere HRV-Probs rein) oder gleich algo12. Der Wert dieses Systems bleibt:
wir fahren den **echten** Algo, können jede Eingabe-Variante gegen GT messen, und
wissen jetzt beweisbar, welcher Hebel wie viel bringt.

## ERGEBNISSE — experimentell bewiesen (2026-08-23, echtes Binary via qemu)

Alle Zahlen: 77 Nächte, ehrlich (algo12 **Out-of-Fold**-Probs, kein Leakage),
durch den echten Zepp-`full`-Pipeline gefahren.

**Diagnose-Kette:**
- Orakel-Test (GT in Byte5 gefüttert): Byte5=deepProb WIRD konsumiert → Deep-
  Recall 0%→**82%**, Acc 45→**70%**. Damit ist der Mechanismus bewiesen.
- Warum meine erste HRV-deepProb schlechter war: Roh-Wrist-RMSSD ist **artefakt-
  invertiert** (bei Bewegung in Light/REM mehr RR-Artefakte → hohe RMSSD; im Deep
  still → niedrig). AUC roh 0.16 (invertiert). Und: **Deep-HR ≈ Light-HR** in
  Whoop-Daten (53.8 vs 53.8) → 1 HR/min trennt Deep/Light NICHT. Nur echte HRV
  trennt: SD1 best-AUC 0.81, RMSSD 0.73, spo2-Varianz 0.71.
- Bester Deep-Detektor den wir haben = **algo12** (Deep-Recall 86%).

**Mechanismus-Korrektur (Decompile, `harness/STAGE_INPUT_SPEC.md`):** Byte5 ist
KEINE Deep-Prob. Es ist ein **Switch**: alle Band-Bytes=0 für 2+ Min → Legacy-HR-
Stager (0% Deep); irgendein Band-Byte≠0 → `csRunSleepAlgo` (Smart-Stager), der
Deep aus **HR+Posture** rechnet. Meine „Deep-Injection" setzt Byte5=255 nur auf
algo12-Deep-Minuten → aktiviert den Smart-Stager gezielt dort, wo Deep ist → er
bestätigt Deep per HR. Funktioniert empirisch (Deep 69%), ist aber algo12-Maske +
Zepp-Smart-Stager, nicht „Zepp rechnet Deep selbst". REM=HR-Varianz (in-code),
Awake=`activity≥61` auf 2 Min — aber hohe Activity killt die Fenstererkennung
(Catch-22, empirisch bestätigt: act×0.3 → 0 Segmente). Darum bleiben REM/Awake zu.

**Der Effekt (headline):**

| Modus | Acc | κ | Deep-Recall | REM | Awake |
|---|---:|---:|---:|---:|---:|
| Zepp baseline (HR+Activity) | **49.8%** | — | 3% | 0% | 0% |
| Zepp + Deep-Probs (Byte5) | **62.1%** | — | **69%** | 0% | 0% |
| Hybrid (Zepp Deep/Light + algo12 REM/Awake) | **69.4%** | — | 58% | 87% | 59% |
| algo12 (unser, Referenz) | **74.8–76.9%** | — | 80% | 67% | 45–74% |

**Harte Grenze gefunden:** REM (Byte6) und Awake sind **nicht** in den Zepp-
Binary injizierbar — sie werden in-code (`find_rem`, `find_awake`) aus band-
spezifischen Features berechnet, die Whoops Minuten-Strom nicht reproduziert.
Byte6=255 → kein REM; mode7 injizieren → wrackt das Ergebnis. Deshalb deckelt
der reine Zepp-Binary bei ~62%.

## FAZIT (Antwort auf „was brauchen wir")

1. **Kein weiteres Zepp-Binary und kein Original-Band nötig.** Der Zepp-Phone-
   Algo ist ein Glätter, der band-vorberechnete Stage-Wahrscheinlichkeiten
   braucht. Auf Whoop-Daten können wir nur **Deep** einspeisen (→62%); REM/Awake
   sind zu. Selbst wenn wir die Band-Firmware hätten: sie rechnet Probs aus PPG/
   HRV — genau das Signal, das wir mit algo12 schon **besser** klassifizieren.
2. **Das „near-perfect"-Ergebnis existiert bereits: algo12 (76.9%, alle Stages
   ≥73% Recall).** Das ist der Stager, den man deployt.
3. **Zepp durch unsere Probs zu routen degradiert sie** (Hybrid 69% < algo12
   77%). Es gibt KEINE Config, in der Zepp-auf-Whoop algo12 schlägt.

Der Wert dieses Systems bleibt: es fährt den **echten** Algo (bewiesen), misst
jede Eingabe-Variante gegen GT, und liefert den Effekt Deep 3%→69% / 49.8%→62.1%
als Cross-Check. Für Produktion: algo12.

Reproduktion: `eval/run_eval_enhanced.py` → `web/compare_data.json` → Dashboard.
Deep-Prob-Quelle: algo12 OOF `p4[:,2]`; eingespeist in algo-Record Byte5
(`>=0.4 → 255`). Prob-Mechanik: `harness/SLEEPINFO_LAYOUT.md`.

---

## Zepp 10.8.1 (2026-09-13): no new sleep algorithm

Checked because a newer app could mean a newer stager. It does not.

Pulled `10.8.1-play` (both the APKPure `.xapk` and the APKMirror `.apkm` with the
arm64 split) and diffed `libdataProcess.so` against the pinned `10.5.1-play`. At app
level exactly **12 symbols appear and 4 change linkage** — the staging entry points
(`csRunSleepAlgo`, `HeartRateClass::sleep_stage`, `combineTwoSleepAlgorithmResults`,
`DataProcess::processData`) are untouched.

What is new:

- `DataProcess::setFirmwareVersion(const char*)` + `DataProcess::shouldRunSleepAlgo()`
  — the phone library now asks the band's firmware version whether it should run the
  sleep algorithm at all. More evidence that the real stager lives in band firmware.
- `restHeartRateByLinearRegression` gains a shipped model: `featureMean`, `featureStd`,
  `linearRegressionModel` (8 doubles each, standardised linear regression for resting HR):

  ```
  mean = [28.201, 0.7786, 171.824, 66.673, 59.873, 60.770, 0.0650, 0.0232]   # age, sex, cm, kg, HR stats, 2 HRV-ish
  std  = [ 8.595, 0.4152,   7.627, 12.884,  6.356,  6.152, 0.0235, 0.0214]
  coef = [-0.0617, -0.1019, -0.0541, -0.0388, 3.8678, 1.0020, -0.2595, -0.0337]
  ```
- `psiSleepFeature2Range` — nine (min, max) float32 clamp ranges for a "PSI sleep
  feature" set: (20,900) (0,0.0079) (0,0.1583) (0,517.5) (1062,2008) (0.0234,0.3095)
  (0,0.3095) (1598,2217) (0.1974,1.0).
- `libreadiness.so` shrank from 133 KB to 14 KB in 10.8.1 — the readiness/recovery
  algorithm we ported is no longer in the app's native code. Our extraction of it
  (`algorithms/algo_zepp_recovery/`) came from 10.5.1 and is now the only copy we have.

**Proof it changes nothing for us:** the 10.8.1 arm64 `libdataProcess.so` (same guarded
`APPLogPrintf` patch, its site moved to `0x31520`) was run through `apps/zepp-kt` on the
same 85 nights: full pipeline **40.1 %**, window-locked stager **52.7 %**, kappa **0.19**
— identical to 10.5.1, to the decimal. The APK version is not the limiting factor.
