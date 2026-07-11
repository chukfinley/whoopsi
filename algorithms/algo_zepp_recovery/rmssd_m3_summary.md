# M3 — Combined RMSSD Recipe (SWS window x artifact rejection)

Nights: **81** with GT hypnogram + RR + Whoop HRV.  Calibration target = Whoop HRV median **91.0 ms** (physiological GT, NOT recovery).

## RMSSD recipe vs Whoop HRV

| combo (window \| artifact) | n | Pearson r | MAE (ms) | median RMSSD | median÷91 | composite |
|---|--:|--:|--:|--:|--:|--:|
| deep_only \| zepp | 79 | 0.705 | 11.34 | 81.5 | 0.896 | 0.601 |
| deep_only \| kubios25 | 80 | 0.503 | 16.32 | 90.5 | 0.994 | 0.497 |
| deep_light \| malik20 | 80 | 0.5 | 12.73 | 88.8 | 0.976 | 0.476 |
| deep_only \| zepp+malik | 79 | 0.64 | 12.64 | 75.4 | 0.829 | 0.469 |
| whole_night \| malik20 | 80 | 0.493 | 12.1 | 88.0 | 0.967 | 0.46 |
| last_deep \| kubios25 | 76 | 0.458 | 19.98 | 90.3 | 0.993 | 0.451 |
| whole_night \| zepp+malik | 79 | 0.469 | 11.69 | 89.2 | 0.98 | 0.449 |
| last_deep \| zepp | 76 | 0.474 | 17.46 | 88.7 | 0.975 | 0.449 |
| deep_light \| zepp+malik | 79 | 0.462 | 12.28 | 89.4 | 0.982 | 0.444 |
| deep_only \| malik20 | 80 | 0.59 | 13.35 | 75.9 | 0.834 | 0.424 |
| last_deep \| zepp+malik | 76 | 0.459 | 14.15 | 85.4 | 0.939 | 0.398 |
| last_deep \| malik20 | 76 | 0.437 | 14.24 | 86.6 | 0.952 | 0.389 |
| last_deep \| abscap150 | 76 | 0.445 | 14.88 | 75.6 | 0.831 | 0.276 |
| deep_light \| zepp | 81 | 0.519 | 28.22 | 113.9 | 1.252 | 0.267 |
| deep_only \| abscap150 | 80 | 0.501 | 20.0 | 69.4 | 0.763 | 0.264 |
| whole_night \| zepp | 81 | 0.54 | 35.53 | 122.3 | 1.344 | 0.196 |
| deep_light \| abscap150 | 80 | 0.346 | 16.6 | 73.9 | 0.812 | 0.158 |
| deep_light \| kubios25 | 81 | 0.444 | 30.52 | 117.9 | 1.296 | 0.148 |
| whole_night \| kubios25 | 81 | 0.472 | 34.04 | 121.6 | 1.337 | 0.135 |
| whole_night \| abscap150 | 80 | 0.334 | 17.21 | 72.2 | 0.794 | 0.128 |

**Winner: `deep_only|zepp`** (window=`deep_only`, artifact=`zepp`) — r=0.705, MAE=11.34 ms, median=81.5 ms (ratio 0.896).

## Recovery ladder (Zepp HRV+RHR vs Whoop recovery)

| step | combo | HRV r | HRV MAE | HRV median | ratio | Recovery r | Recovery MAE |
|---|---|--:|--:|--:|--:|--:|--:|
| whole-night baseline (zepp) | whole_night \| zepp | 0.54 | 35.53 | 122.3 | 1.344 | 0.011 | 20.59 |
| lever B only / artifact (whole_night \| malik20) | whole_night \| malik20 | 0.493 | 12.1 | 88.0 | 0.967 | 0.319 | 18.86 |
| lever A only / window (deep_only \| zepp) | deep_only \| zepp | 0.705 | 11.34 | 81.5 | 0.896 | 0.26 | 18.21 |

**Ceiling** (Zepp formula fed Whoop's OWN HRV+RHR): recovery r=0.699, MAE=15.12 (n=81). This is the best recovery correlation the ported formula can reach; the gap from the winner to this ceiling is the residual RR-extraction loss, the gap from the ceiling to r=1.0 is formula/feature loss (Whoop also uses skin-temp, resp-rate, SpO2 which we do not port).
