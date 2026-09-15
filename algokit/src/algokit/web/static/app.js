// The UI calculates nothing. It loads precomputed JSON and draws it.
const COLOR = { wake: "#e0a458", light: "#5b8fd8", deep: "#2f4b8f", rem: "#9b6ed8" };
const CHAR = { W: "wake", L: "light", D: "deep", R: "rem" };
const STAGES = ["wake", "light", "deep", "rem"];
const LEVEL = { wake: 0, rem: 1, light: 2, deep: 3 };

const $ = (s, r = document) => r.querySelector(s);
const el = (t, c, x) => { const n = document.createElement(t); if (c) n.className = c;
  if (x !== undefined) n.textContent = x; return n; };
const pct = (v) => (v === null || v === undefined ? "–" : (v * 100).toFixed(1) + "%");
const num = (v, d = 1) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
const sgn = (v, d = 0) => (v === null || v === undefined ? "–"
  : (v >= 0 ? "+" : "") + Number(v).toFixed(d));
const hhmm = (ts) => { const d = new Date(ts * 1000);
  return String(d.getUTCHours()).padStart(2, "0") + ":" + String(d.getUTCMinutes()).padStart(2, "0"); };

let INDEX = null, DAYS = [], cur = null, view = "day";
let shown = null;   // which algorithms to draw; null = all

// Default view: the best algorithm against Whoop, nothing else. Whoop's own
// hypnogram is always drawn — it is the reference, not a selectable row.
// Everything else stays one checkbox away.
const DEFAULT_SHOWN = ["algo12_ctx"];
const SHOWN_VERSION = "2";

function loadShown(all) {
  try {
    if (localStorage.getItem("algokit.shown.v") === SHOWN_VERSION) {
      const raw = localStorage.getItem("algokit.shown");
      if (raw) {
        const keep = JSON.parse(raw).filter((n) => all.includes(n));
        if (keep.length) return keep;
      }
    }
  } catch (e) { /* storage can be unavailable; defaults are fine */ }
  const pick = DEFAULT_SHOWN.filter((n) => all.includes(n));
  return pick.length ? pick : all.slice();
}
function saveShown() {
  try {
    localStorage.setItem("algokit.shown", JSON.stringify(shown));
    localStorage.setItem("algokit.shown.v", SHOWN_VERSION);
  } catch (e) {}
}
function visible() { return INDEX.algorithms.filter((n) => shown.includes(n)); }

function renderPicker() {
  const box = $("#picks");
  box.innerHTML = "";
  INDEX.algorithms.forEach((n) => {
    const l = el("label");
    const c = document.createElement("input");
    c.type = "checkbox"; c.checked = shown.includes(n);
    c.onchange = () => {
      shown = c.checked ? [...shown, n] : shown.filter((x) => x !== n);
      saveShown();
      if (view === "summary") renderSummary();
      else if (view === "research") renderResearch();
      else select(cur);
    };
    l.appendChild(c);
    l.appendChild(document.createTextNode(n));
    box.appendChild(l);
  });
}
const dayCache = new Map();

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).hint || `HTTP ${r.status}`);
  return r.json();
}

async function boot() {
  try { INDEX = await getJSON("/data/index.json"); }
  catch (e) {
    $("#panel").innerHTML = "";
    $("#panel").appendChild(el("div", "card", "Nothing precomputed yet. Run:  algokit precompute"));
    $("#meta").textContent = e.message;
    return;
  }
  DAYS = INDEX.days;
  shown = loadShown(INDEX.algorithms);
  renderPicker();
  $("#meta").textContent =
    `${INDEX.generated_for_days} days · ${INDEX.first} → ${INDEX.last} · ` +
    `${INDEX.algorithms.length} algorithms · precomputed`;
  renderDayList();
  select(DAYS.length ? DAYS[DAYS.length - 1].date : null);
}

function renderDayList() {
  const q = $("#filter").value.trim();
  const list = $("#days");
  list.innerHTML = "";
  DAYS.filter((d) => !q || d.date.includes(q)).forEach((d) => {
    const b = el("button", d.has_truth ? "" : "notruth", d.date);
    if (cur === d.date) b.classList.add("active");
    b.onclick = () => select(d.date);
    list.appendChild(b);
  });
  $("#daycount").textContent = `${DAYS.length} days`;
}

async function select(date) {
  if (!date) return;
  cur = date;
  renderDayList();
  if (view === "summary") return renderSummary();
  if (view === "research") return renderResearch();
  const panel = $("#panel");
  let d = dayCache.get(date);
  if (!d) {
    panel.innerHTML = "";
    panel.appendChild(el("div", "muted", "loading…"));
    try { d = await getJSON(`/data/day/${date}.json`); dayCache.set(date, d); }
    catch (e) { panel.innerHTML = ""; panel.appendChild(el("div", "card", e.message)); return; }
  }
  renderDay(d);
}

function step(delta) {
  const i = DAYS.findIndex((d) => d.date === cur);
  const j = Math.min(DAYS.length - 1, Math.max(0, i + delta));
  if (j !== i) select(DAYS[j].date);
}

function span(d) {
  let lo = Infinity, hi = -Infinity;
  const consider = (h) => { if (!h) return;
    lo = Math.min(lo, h.start_ts);
    hi = Math.max(hi, h.start_ts + h.stages.length * h.epoch_s); };
  consider(d.truth);
  Object.values(d.algorithms).forEach(consider);
  return lo === Infinity ? null : [lo, hi];
}

function hypCanvas(h, range) {
  const c = el("canvas");
  const W = 1400, H = 40;
  c.width = W; c.height = H;
  const ctx = c.getContext("2d");
  const [lo, hi] = range;
  const total = hi - lo || 1;
  const rowH = H / 4;
  for (let i = 0; i < h.stages.length; i++) {
    const st = CHAR[h.stages[i]] || "wake";
    const t0 = h.start_ts + i * h.epoch_s;
    const x = ((t0 - lo) / total) * W;
    const w = Math.max((h.epoch_s / total) * W, 1);
    ctx.fillStyle = COLOR[st];
    ctx.fillRect(x, LEVEL[st] * rowH, w, rowH);
  }
  return c;
}

function srow(label, sub, h, range, stats, isTruth) {
  const row = el("div", "srow" + (isTruth ? " truth" : ""));
  const n = el("div", "name");
  n.appendChild(document.createTextNode(label));
  if (sub) n.appendChild(el("small", null, sub));
  row.appendChild(n);
  row.appendChild(h ? hypCanvas(h, range) : el("div", "muted", "no result"));
  const s = el("div", "stats");
  s.innerHTML = stats;
  row.appendChild(s);
  return row;
}

function renderDay(d) {
  const p = $("#panel");
  p.innerHTML = "";
  const range = span(d);

  const c = el("div", "card");
  c.appendChild(el("h2", null, `Hypnograms — ${d.date}`));
  if (!range) { c.appendChild(el("div", "muted", "no hypnogram for this day")); p.appendChild(c); return; }

  const stack = el("div", "stack");
  if (d.truth) {
    stack.appendChild(srow("Whoop", "ground truth", d.truth, range,
      `<b>${num(d.truth.tst_min, 0)}</b> min sleep<br>eff ${num(d.truth.efficiency, 0)}%`, true));
  }
  visible().forEach((name) => {
    const a = d.algorithms[name];
    if (!a) { stack.appendChild(srow(name, null, null, range, "–", false)); return; }
    const ag = a.agreement;
    const diff = d.truth ? a.tst_min - d.truth.tst_min : null;
    const cls = diff === null ? "" : (Math.abs(diff) <= 45 ? "pos" : "neg");
    stack.appendChild(srow(name, null, a, range,
      `<b>${ag ? pct(ag.accuracy) : "–"}</b> acc · ${ag ? pct(ag.sleep_wake) : "–"} s/w<br>` +
      `${num(a.tst_min, 0)} min ` +
      (diff === null ? "" : `<span class="${cls}">(${sgn(diff)})</span>`), false));
  });
  c.appendChild(stack);

  const axis = el("div", "axis");
  for (let i = 0; i <= 4; i++) axis.appendChild(el("span", null, hhmm(range[0] + (range[1] - range[0]) * i / 4)));
  c.appendChild(axis);

  const lg = el("div", "legend");
  STAGES.forEach((s) => { const w = el("span"); const i = el("i");
    i.style.background = COLOR[s]; w.appendChild(i);
    w.appendChild(document.createTextNode(s)); lg.appendChild(w); });
  c.appendChild(lg);
  p.appendChild(c);

  // stage minutes
  const sc = el("div", "card");
  sc.appendChild(el("h2", null, "Minutes per stage"));
  const head = ["", ...STAGES, "total sleep"];
  const rows = [];
  if (d.truth) rows.push(["Whoop", ...STAGES.map((s) => num(d.truth.durations[s], 0)),
                          num(d.truth.tst_min, 0)]);
  visible().forEach((name) => {
    const a = d.algorithms[name];
    if (!a) return;
    rows.push([name, ...STAGES.map((s) => num(a.durations[s], 0)), num(a.tst_min, 0)]);
  });
  sc.appendChild(table(head, rows, d.truth ? 0 : -1));
  p.appendChild(sc);

  // daily scores
  const metrics = ["recovery", "strain", "sleep_score", "hrv_ms", "rhr_bpm", "resp_rate", "efficiency"];
  const present = metrics.filter((m) =>
    (d.truth_scores && d.truth_scores[m] !== undefined) ||
    visible().some((n) => d.algorithms[n] && d.algorithms[n].scores &&
                          d.algorithms[n].scores[m] !== undefined));
  if (present.length) {
    const dc = el("div", "card");
    dc.appendChild(el("h2", null, "Daily scores"));
    const r = [];
    if (d.truth_scores) r.push(["Whoop", ...present.map((m) => num(d.truth_scores[m], 1))]);
    visible().forEach((n) => {
      const a = d.algorithms[n];
      if (!a || !a.scores) return;
      r.push([n, ...present.map((m) => num(a.scores[m], 1))]);
    });
    dc.appendChild(table(["", ...present], r, d.truth_scores ? 0 : -1));
    p.appendChild(dc);
  }
}

function table(head, rows, truthRow) {
  const t = el("table");
  const th = el("thead"), hr = el("tr");
  head.forEach((h) => hr.appendChild(el("th", null, h)));
  th.appendChild(hr); t.appendChild(th);
  const tb = el("tbody");
  rows.forEach((r, i) => {
    const tr = el("tr", i === truthRow ? "truthrow" : "");
    r.forEach((v) => tr.appendChild(el("td", null, String(v))));
    tb.appendChild(tr);
  });
  t.appendChild(tb); return t;
}

async function renderResearch() {
  const p = $("#panel");
  p.innerHTML = "";
  p.appendChild(el("div", "muted", "loading…"));
  let rows, ctx;
  try {
    const j = await getJSON("/data/research.json");
    rows = j.rows || []; ctx = j.ctx || [];
  }
  catch (e) { p.innerHTML = ""; p.appendChild(el("div", "card", e.message)); return; }
  p.innerHTML = "";

  if (ctx.length) {
    const c = el("card" in {} ? "div" : "div", "card");
    c.appendChild(el("h2", null, `Context stacker — ${ctx.length} runs`));
    c.appendChild(el("div", "expl",
      "A second stage that reads each window's posteriors together with its " +
      "neighbours', replacing the Viterbi decoder. It exists because the true " +
      "label is already inside the posterior's top two for 95.7% of windows, " +
      "while plain argmax scores 76.6% and the shipped Viterbi 77.3% — under a " +
      "point of roughly nineteen available. Reference: +-8 windows, 79.47%."));
    const t = table(["experiment", "acc", "kappa", "min recall", "feats", ...STAGES],
      ctx.map((r) => {
        const x = r.result || {};
        return [r.experiment, pct(x.acc), num(x.kappa, 4), pct(x.min_recall),
                x.n_features ?? "–",
                ...STAGES.map((s) => {
                  const key = s === "wake" ? "awake" : s;
                  return x.recall ? pct(x.recall[key]) : "–";
                })];
      }), -1);
    [...t.querySelectorAll("tbody tr")].forEach((tr, i) => {
      if ((ctx[i].result || {}).acc > 0.7947) tr.classList.add("win");
      tr.classList.add("clickable");
      tr.onclick = () => showRun(ctx[i]);
    });
    c.appendChild(t);
    p.appendChild(c);
  }

  if (!rows.length && !ctx.length) {
    p.appendChild(el("div", "card", "No tuning runs recorded yet."));
    return;
  }
  const base = rows.find((r) => r.experiment === "baseline");

  const head = el("div", "card");
  head.appendChild(el("h2", null, `Decoder research — ${rows.length} recorded runs`));
  head.appendChild(el("div", "expl",
    "Every run re-decodes the same cached out-of-fold probabilities, so nothing is " +
    "retrained and a configuration scores in about a second. Ranked by objective: " +
    "kappa, minus a penalty for producing the wrong bout structure, with a hard " +
    "penalty if the weakest stage falls more than 1.5pp below baseline. Accuracy " +
    "alone is not the scoreboard — the data is 9% wake and 49% light."));
  const cells = rows.map((r) => {
    const x = r.result || {};
    const better = base && x.objective > base.result.objective;
    return { better, row: [
      r.experiment,
      num(x.objective, 4),
      pct(x.acc),
      num(x.kappa, 4),
      pct(x.min_recall),
      num(x.structure_err, 3),
      ...STAGES.map((s) => {
        const key = s === "wake" ? "awake" : s;
        return x.recall ? pct(x.recall[key]) : "–";
      }),
    ]};
  });
  const t = table(["experiment", "objective", "acc", "kappa", "min recall", "struct err",
                   ...STAGES], cells.map((c) => c.row), -1);
  [...t.querySelectorAll("tbody tr")].forEach((tr, i) => {
    if (cells[i].better) tr.classList.add("win");
    tr.classList.add("clickable");
    tr.onclick = () => showRun(rows[i]);
  });
  head.appendChild(t);
  p.appendChild(head);

  const detail = el("div", "card");
  detail.id = "rundetail";
  detail.appendChild(el("h2", null, "Run detail"));
  detail.appendChild(el("div", "muted", "Click a row."));
  p.appendChild(detail);
}

function showRun(r) {
  const d = $("#rundetail");
  d.innerHTML = "";
  d.appendChild(el("h2", null, `${r.experiment}`));
  if (r.hypothesis) d.appendChild(el("div", "expl", r.hypothesis));
  if (r.notes) d.appendChild(el("div", "expl", r.notes));
  const x = r.result || {};
  if (x.bouts_pred && x.bouts_truth) {
    d.appendChild(el("h2", null, "Bout structure per night"));
    d.appendChild(table(
      ["stage", "bouts (Whoop)", "bouts (run)", "median len (Whoop)", "median len (run)"],
      ["awake", "light", "deep", "rem"].map((s) => [
        s, num(x.bouts_truth[s], 1), num(x.bouts_pred[s], 1),
        x.median_len_truth ? num(x.median_len_truth[s], 0) : "–",
        x.median_len_pred ? num(x.median_len_pred[s], 0) : "–",
      ]), -1));
  }
  d.appendChild(el("h2", null, "Config"));
  d.appendChild(el("div", "cfg", JSON.stringify(r.config)));
}

function renderSummary() {
  const p = $("#panel");
  p.innerHTML = "";
  const c = el("div", "card");
  c.appendChild(el("h2", null, `Overall — ${INDEX.generated_for_days} days`));
  c.appendChild(table(
    ["algorithm", "nights", "4-stage", "kappa", "sleep/wake", "TST MAE", "TST bias"],
    INDEX.summary.filter((s) => shown.includes(s.name)).map((s) => [s.name, s.nights ?? "–", pct(s.accuracy), num(s.kappa, 3),
      pct(s.sleep_wake), s.tst_mae === undefined ? "–" : num(s.tst_mae, 0) + "m",
      s.tst_bias === undefined ? "–" : sgn(s.tst_bias) + "m"]), -1));
  p.appendChild(c);

  const rc = el("div", "card");
  rc.appendChild(el("h2", null, "Per-stage recall"));
  rc.appendChild(table(["algorithm", ...STAGES],
    INDEX.summary.filter((s) => s.recall && shown.includes(s.name))
      .map((s) => [s.name, ...STAGES.map((x) => pct(s.recall[x]))]), -1));
  p.appendChild(rc);

  INDEX.summary.filter((s) => s.daily && s.daily.length && shown.includes(s.name)).forEach((s) => {
    const d = el("div", "card");
    d.appendChild(el("h2", null, `${s.name} — daily scores vs Whoop`));
    d.appendChild(el("div", "muted", s.source));
    d.appendChild(table(["metric", "n", "MAE", "bias", "r"],
      s.daily.map((g) => [g.metric, g.n, num(g.mae, 2), sgn(g.bias, 2), num(g.r, 3)]), -1));
    p.appendChild(d);
  });
}

$("#pick-best").onclick = () => {
  shown = DEFAULT_SHOWN.filter((n) => INDEX.algorithms.includes(n));
  saveShown(); renderPicker();
  if (view === "summary") renderSummary();
  else if (view === "research") renderResearch();
  else select(cur);
};
$("#pick-all").onclick = () => {
  shown = INDEX.algorithms.slice(); saveShown(); renderPicker();
  if (view === "summary") renderSummary();
  else if (view === "research") renderResearch();
  else select(cur);
};
$("#prev").onclick = () => step(-1);
$("#next").onclick = () => step(1);
$("#filter").oninput = renderDayList;
$("#tab-day").onclick = () => { setTab("day"); select(cur); };
function setTab(name) {
  view = name;
  ["day", "summary", "research"].forEach((t) =>
    $(`#tab-${t}`).classList.toggle("active", t === name));
}
$("#tab-summary").onclick = () => { setTab("summary"); renderSummary(); };
$("#tab-research").onclick = () => { setTab("research"); renderResearch(); };
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  if (e.key === "ArrowLeft") step(-1);
  if (e.key === "ArrowRight") step(1);
});

boot();
