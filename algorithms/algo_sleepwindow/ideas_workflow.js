export const meta = {
  name: 'sleepwindow-ideas',
  description: 'Train 30 different sleep-WINDOW detector ideas in parallel, LONO-eval each vs Whoop GT',
  phases: [
    { title: 'Explore', detail: '30 agents, one idea each, LONO eval' },
    { title: 'Rank', detail: 'collect metrics, rank vs 46/77 baseline' },
  ],
}

const API_DOC = `
You are improving a SLEEP-WINDOW detector (onset + offset + duration only, NOT
sleep-stage classification). It must match Whoop's official sleep window.

Working dir: /home/user/git/whoop/algorithms  (run everything from here)
Shared harness: algo_sleepwindow/lib.py  — import as \`from algo_sleepwindow import lib as L\`

BASELINE TO BEAT: correct@30 = 46/77 (60%), correct@60 = 59/77 (77%),
median onset err 12min, wake err 12min, 19 features, HistGBT.

Harness API (lib.py):
  L.load_cache() -> dict {date: night}. Already filtered to trainable nights.
  night["ep_ts"] : np.array of epoch-center seconds (len N, 2-min epochs)
  night["feats"] : list len N of per-epoch dict OR None (invalid epoch)
  night["y"]     : list len N of 1/0/None (1=asleep per Whoop, None=invalid)
  night["gt"]    : (start_ts, end_ts) Whoop official window (epoch secs)
  Per-epoch dict keys: hr_mean hr_min hr_std hr_z hr_below_med hr_z_roll
    hr_z_roll_lg mov_mean mov_std mov_max mov_roll gy_mean gy_std spo tmp
    rmssd rr_mean hod_sin hod_cos cnt
  (NOTE: only per-epoch SCALARS are cached, no raw sub-epoch signal. Build any
   new feature from these scalars and their TIMELINE, e.g. slopes, rolling
   stats, percentiles, still-stretch lengths, night-level aggregates.)
  L.epoch_series(night, key) -> np.array over ALL epochs (nan where invalid).

  L.evaluate(build_features=..., model_fn=..., tol=30, sweep=True, label='...')
    build_features(night) -> (X 2D float array, idxs 1D int, names list)
        X[k] = feature vector for valid epoch idxs[k]. idxs MUST index into
        night["feats"] positions (use same order as you emit rows).
    model_fn() -> fresh sklearn-like classifier (default HistGBT). Must have
        fit(X,y) and predict_proba(X) (or predict). Keep it LIGHT: n_jobs=1,
        modest size — 10 of you run concurrently on a 12-core box.
    Returns metrics dict AND prints one line:
      [label] correct@30=.. /77 (..%) | @60=.. | onErr=.. wakeErr=.. | thr/bridge/min_run | feats=..
    evaluate() sweeps post-proc (thr/bridge/min_run) automatically.

  For POST-PROCESSING ideas: you may bypass model changes and instead compute
  your own onset/offset from oof probabilities. Easiest path: run a normal
  evaluate() to get baseline, then copy L.extract_window and modify it, and
  re-score. Or implement fully custom: fit LONO yourself using L.default_model(),
  collect per-night probs, apply your decoder, compute correct@30/@60 by
  comparing your (onset,offset) to night["gt"] (abs diff <= tol*60 secs on BOTH).

  For REGRESSION ideas (predict onset/offset minutes directly): build one
  night-level feature vector per night, LONO-regress the onset & offset
  minutes-from-window-start, convert back to epoch secs, score correct@30/@60.

REQUIREMENTS:
  1. Write your variant to algo_sleepwindow/variants/idea_{ID}.py (create dir).
  2. It must print the final metrics clearly (correct@30, correct@60, median
     onset/wake err). Run it: \`python3 algo_sleepwindow/variants/idea_{ID}.py\`
     from /home/user/git/whoop/algorithms. Timeout generously (LONO ~1-3 min).
  3. If it errors, FIX and re-run until you get real numbers. Do not fabricate.
  4. Return the measured numbers. If the idea genuinely underperforms, report
     the real (lower) numbers honestly — that is a valid result.
`

const IDEAS = [
  [1,  'HR dynamics++', 'Add HR 1st+2nd derivative over the epoch timeline (diff of hr_mean, diff-of-diff), plus very-long rolling HR baseline (±60min, ±90min) and deviation-from-baseline. Keep all base features, append these.'],
  [2,  'Skin-temp trend', 'Add skin-temperature features: temp slope over ±20min, temp z-score per night, temp rise-from-evening-baseline (asleep skin temp rises). tmp key may be 0 when missing — handle NaN/0 gracefully (mask, forward-fill).'],
  [3,  'SpO2 stability', 'Add SpO2 features: rolling std/variability of spo over ±20min, min spo, fraction of valid spo readings. Low variability + valid readings correlate with stable sleep. Handle spo==0 as missing.'],
  [4,  'Proper HRV set', 'Improve HRV: from rmssd + rr_mean timeline build per-night z-scored rmssd, rolling rmssd (±20min), rmssd/rr_mean ratio, and a coefficient-of-variation proxy. HRV rises in sleep. Add to base features.'],
  [5,  'Respiration proxy', 'Build a respiration-stability proxy from hr_std and rr_mean timelines: rolling variance of hr_std (breathing regularity), and low-frequency oscillation proxy = std of hr_z_roll over ±30min. Add to base.'],
  [6,  'Actigraphy bouts', 'Build actigraphy-style movement features from mov_std/mov_max timeline: count of movement bursts (mov_std above per-night 75th pct) in rolling ±20min, time since last burst, burst rate. Classic sleep/wake actigraphy signal.'],
  [7,  'Gyro-focused', 'Emphasize gyro: gy_mean/gy_std per-night z-scores, rolling gyro activity (±10, ±30min), longest low-gyro stretch. Test whether gyro alone + HR beats the full base set. Include hr_z + circadian too.'],
  [8,  'Stillness runs', 'Compute, per epoch, the length of the current low-movement run (consecutive epochs with mov_std below per-night median) forward and backward, and longest still stretch nearby. Long stillness = sleep. Add to base.'],
  [9,  'Rich circadian', 'Replace/augment circadian features: hours-from-local-midnight, hours-from-typical-sleep-onset (use 01:00 as anchor), a night-prior gaussian bump centered ~03:00, plus hod_sin/cos harmonics (2x freq). Add to base.'],
  [10, 'HR percentile ctx', 'Add trailing/leading HR percentile features: rank of hr_mean within trailing 3h and within whole night, and gap between current hr and night-min. Sleep = HR near night minimum. Add to base.'],
  [11, 'Temp×HR interact', 'Add interaction features: hr_z * tmp_z, hr_z * mov_std, hr_below_med * (asleep-ness proxies). Non-linear cross terms the tree may not find easily. Add to base.'],
  [12, 'Quality-weighted', 'Add signal-quality/coverage features: cnt (samples per epoch), fraction of valid neighbors, and gate features. Then also pass sample_weight to the model via a custom model_fn wrapper if helpful, OR just add as features. Add to base.'],
  [13, 'LogReg', 'Use plain LogisticRegression (standardize features first via a Pipeline with StandardScaler; max_iter=1000). Same base features. Test if a simple linear model generalizes better on 77 nights.'],
  [14, 'RandomForest', 'Use RandomForestClassifier (n_estimators=300, max_depth=8, n_jobs=1, class_weight="balanced"). Same base features.'],
  [15, 'GBT deep tune', 'Tune HistGradientBoosting: try max_depth 3 vs 8, max_iter 500, learning_rate 0.03, min_samples_leaf 30, l2 2.0. Pick the config with best correct@30. Same base features.'],
  [16, 'Wake-weighted', 'Handle class imbalance for the WAKE edges: use HistGBT with class_weight or sample_weight up-weighting epochs near the GT onset/offset transitions (within 20min of an edge) so edges are sharper. Same base features.'],
  [17, 'Calibrated probs', 'Wrap HistGBT in CalibratedClassifierCV (isotonic, cv=3) so the probability timeline is better calibrated before thresholding. Same base features.'],
  [18, 'Split ensemble', 'Train TWO models: one on HR/HRV features only, one on movement/gyro features only. Average their probabilities (implement a small wrapper model_fn returning an object whose predict_proba averages both). Same base feature pool, split by group.'],
  [19, 'ExtraTrees', 'Use ExtraTreesClassifier (n_estimators=400, max_depth=None, min_samples_leaf=20, n_jobs=1, class_weight="balanced"). Same base features.'],
  [20, 'Shallow MLP', 'Use MLPClassifier (hidden_layer_sizes=(64,32), alpha=1e-3, max_iter=400, early_stopping=True) inside a StandardScaler pipeline. Same base features.'],
  [21, 'Many-leaf GBT', 'HistGBT with max_leaf_nodes=63, max_iter=400, learning_rate=0.04, early_stopping=True. Same base features. Compare vs baseline depth-5.'],
  [22, 'HMM/Viterbi decode', 'Keep baseline model+features. Replace the threshold decoder: run a 2-state (sleep/wake) HMM/Viterbi over the per-epoch sleep probability (emission = prob, learn or hand-set transition penalties favoring long runs). Extract the single main sleep run from the Viterbi path. Implement custom LONO+decode; compare correct@30/@60.'],
  [23, 'Hysteresis edges', 'Keep baseline model. Custom decoder with hysteresis: enter-sleep threshold high (e.g. 0.6) to start a bout, stay-asleep threshold low (e.g. 0.3) to continue, symmetric for wake. Sweep enter/exit thresholds. This sharpens onset/offset. Custom LONO+decode.'],
  [24, 'Otsu per-night thr', 'Keep baseline model. Instead of a global threshold, compute a per-night threshold from that single night probability distribution (Otsu / valley between two modes). Then main-bout extraction. Custom LONO+decode; compare.'],
  [25, 'Edge refinement 30s', 'Keep baseline model+decoder to get a coarse bout. Then REFINE onset/offset by searching ±20min around each edge for the sharpest HR/movement transition point (max change in hr_z or mov). Report whether edge errors shrink. Custom.'],
  [26, 'Gap-merge naps', 'Whoop sometimes reports ONE long window merging an evening nap + main sleep (e.g. 18:17->09:28). Modify the decoder to MERGE two large bouts separated by a long awake gap when both are substantial and within the night. Test if it fixes the big onset outliers. Custom decoder.'],
  [27, 'Circadian search', 'Keep baseline model. Constrain the main-bout search to a circadian window (only consider sleep starting 19:00-04:00 and the longest run within 19:00-13:00). Test if it removes daytime false bouts. Custom decoder.'],
  [28, 'Edge classifiers', 'Train TWO dedicated binary classifiers: "is this epoch the ONSET transition" and "is this the OFFSET transition" (label epochs within ±10min of GT edge as positive). At inference pick argmax onset-prob before argmax offset-prob (onset<offset). Compare correct@30/@60. Custom.'],
  [29, 'Drop nap outliers', 'Some GT nights are extreme (>13h windows, evening naps merged). Detect+EXCLUDE these outlier nights FROM TRAINING (not from eval) — e.g. drop nights whose GT duration > 12h or onset before 20:00 from the training fold. Keep evaluating on all. Test if cleaner training helps the normal nights.'],
  [30, 'Direct regression', 'Skip per-epoch classification. Build ONE night-level feature vector (aggregates: HR min/median, time-of-hr-minimum, movement profile percentiles, first/last low-movement epoch, circadian stats) and LONO-REGRESS onset-minutes and offset-minutes directly (two GradientBoostingRegressors). Convert to epoch secs, score correct@30/@60.'],
]

phase('Explore')
log(`Launching ${IDEAS.length} idea agents (baseline: 46/77 @30, 59/77 @60)`)

const SCHEMA = {
  type: 'object',
  required: ['idea_id', 'title', 'ran', 'correct30', 'correct60', 'n'],
  properties: {
    idea_id: { type: 'integer' },
    title: { type: 'string' },
    ran: { type: 'boolean', description: 'true if the variant actually ran and produced real numbers' },
    correct30: { type: 'integer', description: 'nights within ±30min on BOTH edges (of n)' },
    correct60: { type: 'integer', description: 'nights within ±60min on BOTH edges (of n)' },
    n: { type: 'integer', description: 'nights evaluated (should be ~77)' },
    median_onset_err: { type: 'number' },
    median_wake_err: { type: 'number' },
    best_params: { type: 'string', description: 'thr/bridge/min_run or model config chosen' },
    n_features: { type: 'integer' },
    beats_baseline: { type: 'boolean' },
    notes: { type: 'string', description: '1-3 sentences: what worked / why / caveats' },
    script_path: { type: 'string' },
  },
}

const results = await parallel(IDEAS.map(([id, title, instr]) => () =>
  agent(
    `${API_DOC}\n\n=== YOUR IDEA #${id}: ${title} ===\n${instr}\n\n` +
    `Implement it, run it, get REAL measured numbers, return them. ` +
    `Set beats_baseline=true only if correct30 > 46 OR (correct30==46 AND correct60 > 59).`,
    { label: `idea${id}:${title}`, phase: 'Explore', schema: SCHEMA, agentType: 'general-purpose' }
  ).catch(() => ({ idea_id: id, title, ran: false, correct30: 0, correct60: 0, n: 0, notes: 'agent errored' }))
))

phase('Rank')
const clean = results.filter(Boolean)
const ranked = clean.sort((a, b) =>
  (b.correct30 - a.correct30) || (b.correct60 - a.correct60))
log('=== RANKED RESULTS (by correct@30) ===')
for (const r of ranked) {
  log(`#${r.idea_id} ${r.title}: @30=${r.correct30}/${r.n} @60=${r.correct60} ` +
      `onErr=${r.median_onset_err ?? '?'} wakeErr=${r.median_wake_err ?? '?'} ` +
      `${r.beats_baseline ? 'BEATS' : ''} — ${r.notes ?? ''}`)
}
const winners = ranked.filter(r => r.beats_baseline && r.ran)
log(`\n${winners.length} ideas beat baseline (46/77 @30).`)
return { baseline: { correct30: 46, correct60: 59, n: 77 }, ranked, winners }
