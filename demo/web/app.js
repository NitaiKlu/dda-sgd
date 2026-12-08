/* DDA-SGD poster demo — UI. No third-party code; talks only to the local server. */
"use strict";

const ROUNDS = 100000;
const METHODS = [
  { id: "dsgd", name: "D-SGD", color: "#a87b2a", width: 2.5,
    how: "Each round: 1 gradient at its own model, then 1 gossip message to neighbours." },
  { id: "dat_sgd", name: "DAT-SGD", color: "#1d8fb8", width: 2.5,
    how: "Each round: 1 gradient at an averaged model, then 2 gossip messages." },
  { id: "dda", name: "DDA-SGD", color: "#b03a66", width: 4, ours: true,
    how: "Collects B gradients at a fixed point while gossiping B rounds, then one accelerated step." },
];
const PRESETS = [
  { key: "1", label: "Ring · 25", s: { preset: "ring", workers: 25, sigma2: 1, zeta2: 1, schedule: "auto", block: "auto" } },
  { key: "2", label: "Torus · 100", s: { preset: "torus", workers: 100, sigma2: 1, zeta2: 1, schedule: "auto", block: "auto" } },
  { key: "3", label: "Ring · 100", s: { preset: "ring", workers: 100, sigma2: 1, zeta2: 1, schedule: "auto", block: "auto" } },
  { key: "4", label: "Torus · 9", s: { preset: "torus", workers: 9, sigma2: 1, zeta2: 1, schedule: "auto", block: "auto" } },
  { key: "5", label: "Ring · 25 · ζ²=10", s: { preset: "ring", workers: 25, sigma2: 1, zeta2: 10, schedule: "auto", block: "auto" } },
];
const GRAPHS = [
  { id: "ring", label: "Ring", paper: true }, { id: "torus", label: "Torus", paper: true },
  { id: "path", label: "Path" }, { id: "grid", label: "Grid" }, { id: "complete", label: "Complete" },
  { id: "star", label: "Star" }, { id: "random", label: "Random" },
];
const VARIANCES = [0.1, 0.3, 1, 3, 10];
const BLOCKS = [10, 25, 50, 100, 200, 250, 400, 500, 625, 1000, 1250, 2000, 2500];
const STORY = [
  { until: 0.55, text: "Every dot is a worker with its own data. Workers only talk to their neighbours." },
  { until: 1.7, text: "Colour = how far a worker's model is from the group average. Pale = they agree." },
  { until: 3.7, text: "DDA-SGD averages B gradients at a fixed point while gossip syncs the workers. Slower start…", spot: "dda" },
  { until: 5.01, text: "…then it accelerates: synced workers + big minibatches = far lower error at the finish." },
];
const REVEAL_MS = 2500;  // pre-tuned presets: sweep the tried step sizes in before the replay
// Playback: virtual seconds -> log10(round). Fast through early decades, slower at the finish.
const PLAY_KNOTS = [[0, 0], [1.2, 1], [3.6, 3], [7.4, 4], [13.5, 5]];

const $ = (id) => document.getElementById(id);
const svgNS = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}, parent) => {
  const node = document.createElementNS(svgNS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
};

const state = {
  s: { preset: "ring", workers: 25, sigma2: 1, zeta2: 1, seed: 0, schedule: "auto", block: "auto", edited: false, edges: [] },
  layout: null, info: null, mode: "story", editing: false, selected: null,
  phase: "idle", job: null, plan: null, frames: {}, status: {}, results: {}, progress: {},
  v: 0, playing: false, lastTick: 0, idleTimer: 0, paper: null, cursorLog: 0,
};

/* ------------------------------------------------------------------ graphs */
function rng(seed) { let a = seed >>> 0; return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
function gridShape(preset, n) {
  const side = Math.floor(Math.sqrt(n));
  if (preset === "torus") return [side, side];
  let rows = 1; for (let r = 1; r <= side; r++) if (n % r === 0) rows = r;
  return [rows, n / rows];
}
function connected(n, edges) {
  const nb = Array.from({ length: n }, () => []);
  for (const [i, j] of edges) { nb[i].push(j); nb[j].push(i); }
  const seen = new Set([0]); const stack = [0];
  while (stack.length) for (const j of nb[stack.pop()]) if (!seen.has(j)) { seen.add(j); stack.push(j); }
  return seen.size === n;
}
function buildLayout(preset, n, seed) {
  const pos = [], edges = new Map(), wrap = new Set();
  const add = (i, j, isWrap) => { if (i === j) return; const a = Math.min(i, j), b = Math.max(i, j); const k = a + "-" + b; edges.set(k, [a, b]); if (isWrap) wrap.add(k); };
  const circle = (count, offset = 0, r = 0.42, gap = 0) => { for (let i = 0; i < count; i++) { const a = -Math.PI / 2 + (2 * Math.PI - gap) * i / (count - (gap ? 1 : 0)) + gap / 2; pos[i + offset] = [0.5 + r * Math.cos(a), 0.5 + r * Math.sin(a)]; } };
  if (preset === "ring" || preset === "complete") {
    circle(n); for (let i = 0; i < n; i++) { if (preset === "ring") add(i, (i + 1) % n); else for (let j = i + 1; j < n; j++) add(i, j); }
  } else if (preset === "path") {
    circle(n, 0, 0.42, 0.55); for (let i = 0; i + 1 < n; i++) add(i, i + 1);
  } else if (preset === "star") {
    pos[0] = [0.5, 0.5]; circle(n - 1, 1); for (let i = 1; i < n; i++) add(0, i);
  } else if (preset === "torus" || preset === "grid") {
    const [rows, cols] = gridShape(preset, n);
    const span = 0.84, step = span / Math.max(rows, cols);
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const i = r * cols + c;
      pos[i] = [0.5 + (c - (cols - 1) / 2) * step, 0.5 + (r - (rows - 1) / 2) * step];
    }
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const i = r * cols + c;
      if (preset === "torus" || c + 1 < cols) add(i, r * cols + (c + 1) % cols, c + 1 === cols && cols > 2);
      if (preset === "torus" || r + 1 < rows) add(i, ((r + 1) % rows) * cols + c, r + 1 === rows && rows > 2);
    }
  } else if (preset === "random") {
    const rand = rng(1000 + seed * 7919 + n);
    let radius = 1.6 * Math.sqrt(Math.log(Math.max(n, 2)) / (Math.PI * n)) + 0.02;
    for (let attempt = 0; attempt < 400; attempt++) {
      const pts = Array.from({ length: n }, () => [rand(), rand()]);
      const list = [];
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) < radius) list.push([i, j]);
      if (connected(n, list)) { pts.forEach((p, i) => (pos[i] = [0.07 + 0.86 * p[0], 0.07 + 0.86 * p[1]])); list.forEach(([i, j]) => add(i, j)); break; }
      radius *= 1.05;
    }
  }
  return { pos, edges, wrap };
}
function snapWorkers(preset, n) {
  n = Math.max(4, Math.min(100, Math.round(n)));
  if (preset === "torus") { const s = Math.max(2, Math.round(Math.sqrt(n))); return Math.min(100, s * s); }
  return n;
}
function edgeList() { return Array.from(state.layout.edges.values()); }

/* ------------------------------------------------------------------ format */
const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
function sci(x, digits = 2) {
  if (x === null || x === undefined || !isFinite(x)) return "diverged";
  if (x === 0) return "0";
  const e = Math.floor(Math.log10(Math.abs(x)));
  if (e >= -2 && e <= 2) return x.toPrecision(digits);
  const m = x / 10 ** e;
  return `${m.toFixed(digits - 1)}·10${String(e).split("").map((c) => SUP[c]).join("")}`;
}
function pow10(e) { return "10" + String(e).split("").map((c) => SUP[c]).join(""); }
function times(x) { return x >= 1000 ? Number(x.toPrecision(2)).toLocaleString("en-US") : x >= 10 ? x.toFixed(0) : x.toFixed(1); }
function roundsText(step) { return Math.round(step).toLocaleString("en-US"); }

/* ------------------------------------------------------------------ colour */
const LOW = [176, 58, 102], MID = [244, 241, 245], HIGH = [91, 99, 196];  // poster: #b03a66 / #f4f1f5 / #5b63c4
function nodeColour(v) {
  if (v === null || v === undefined || !isFinite(v)) return "#ffffff";
  const mag = Math.abs(v);
  const t = Math.max(0, Math.min(1, (Math.log10(mag + 1e-300) + 5.5) / 5));  // 3e-6 -> pale, 0.3 -> full
  const end = v < 0 ? LOW : HIGH;
  const c = MID.map((m, k) => Math.round(m + (end[k] - m) * t));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

/* ------------------------------------------------------------------ networks */
const panels = {};
function buildPanels() {
  const host = $("nets"); host.innerHTML = "";
  for (const m of METHODS) {
    const art = document.createElement("article");
    art.className = "net" + (m.ours ? " ours" : "");
    art.dataset.method = m.id;
    art.innerHTML = `<header><h2><span class="swatch" style="background:${m.color}"></span>${m.name}${m.ours ? '<span class="tag">ours</span>' : ""}</h2>
      <p class="how">${m.how}</p></header><svg viewBox="0 0 100 100" preserveAspectRatio="xMidYMid meet" aria-label="${m.name} network"></svg>
      <div class="foot"><div><span class="err">—</span> <span class="errlabel">error</span></div><div class="block"></div></div>`;
    host.appendChild(art);
    panels[m.id] = { art, svg: art.querySelector("svg"), err: art.querySelector(".err"), block: art.querySelector(".block"), nodes: [] };
  }
}
function drawNetworks() {
  const { pos } = state.layout; const n = state.s.workers;
  const r = state.s.preset === "ring" || state.s.preset === "path" || state.s.preset === "complete"
    ? Math.max(1.25, Math.min(4.2, 120 / n)) : Math.max(1.3, Math.min(4.2, 30 / Math.sqrt(n) * 0.55));
  for (const m of METHODS) {
    const p = panels[m.id]; p.svg.innerHTML = ""; p.nodes = [];
    const ge = el("g", {}, p.svg), gn = el("g", {}, p.svg);
    for (const [k, [i, j]] of state.layout.edges) {
      const [x1, y1] = pos[i], [x2, y2] = pos[j];
      if (state.layout.wrap.has(k)) {  // torus wrap-around: two short stubs pointing outward
        const dx = x2 - x1, dy = y2 - y1, ux = -Math.sign(dx) * (Math.abs(dx) > Math.abs(dy) ? 1 : 0), uy = -Math.sign(dy) * (Math.abs(dy) >= Math.abs(dx) ? 1 : 0);
        for (const [x, y, sx, sy] of [[x1, y1, ux, uy], [x2, y2, -ux, -uy]]) el("line", { x1: x * 100, y1: y * 100, x2: x * 100 + sx * 5, y2: y * 100 + sy * 5, class: "edge wrap" }, ge);
      } else el("line", { x1: x1 * 100, y1: y1 * 100, x2: x2 * 100, y2: y2 * 100, class: "edge" }, ge);
    }
    for (let i = 0; i < n; i++) {
      const c = el("circle", { cx: pos[i][0] * 100, cy: pos[i][1] * 100, r, class: "node", fill: "#ffffff", "stroke-width": r > 2.5 ? 0.45 : r > 1.8 ? 0.25 : 0.12 }, gn);
      c.addEventListener("click", () => nodeClicked(i));
      p.nodes.push(c);
    }
    p.svg.classList.toggle("editing", state.editing);
  }
}
function nodeClicked(i) {
  if (!state.editing || state.phase === "running") return;
  if (state.selected === null) { state.selected = i; markSelected(); return; }
  if (state.selected !== i) {
    const a = Math.min(i, state.selected), b = Math.max(i, state.selected), k = a + "-" + b;
    if (state.layout.edges.has(k)) { state.layout.edges.delete(k); state.layout.wrap.delete(k); } else state.layout.edges.set(k, [a, b]);
    state.s.edited = true;
  }
  state.selected = null; drawNetworks(); markSelected(); settingsChanged();
}
function markSelected() { for (const m of METHODS) panels[m.id].nodes.forEach((c, i) => c.classList.toggle("sel", i === state.selected)); }
function paintNodes(method, frame) {
  const p = panels[method]; if (!frame) { p.nodes.forEach((c) => c.setAttribute("fill", "#ffffff")); return; }
  frame.deviation.forEach((v, i) => p.nodes[i] && p.nodes[i].setAttribute("fill", nodeColour(v)));
}

/* ------------------------------------------------------------------ chart */
const chart = { w: 0, h: 0, pad: { l: 58, r: 92, t: 12, b: 34 }, ymin: -11, ymax: 2.5 };
function chartScales() {
  const svg = $("chart"); const box = svg.getBoundingClientRect();
  chart.w = Math.max(200, box.width); chart.h = Math.max(120, box.height);
  svg.setAttribute("viewBox", `0 0 ${chart.w} ${chart.h}`);
  const { l, r, t, b } = chart.pad;
  chart.x = (lg) => l + (lg / 5) * (chart.w - l - r);
  chart.y = (lg) => t + (chart.ymax - lg) / (chart.ymax - chart.ymin) * (chart.h - t - b);
}
function drawChartFrame() {
  chartScales();
  const svg = $("chart"); svg.innerHTML = "";
  const ax = el("g", { class: "axis" }, svg);
  for (let e = Math.ceil(chart.ymin); e <= Math.floor(chart.ymax); e++) {
    el("line", { x1: chart.x(0), x2: chart.x(5), y1: chart.y(e), y2: chart.y(e) }, ax);
    if ((e - Math.ceil(chart.ymin)) % 2 === 0 || chart.ymax - chart.ymin < 8) { const t = el("text", { x: chart.x(0) - 8, y: chart.y(e) + 4, "text-anchor": "end" }, ax); t.textContent = pow10(e); }
  }
  for (let e = 0; e <= 5; e++) { const t = el("text", { x: chart.x(e), y: chart.h - chart.pad.b + 18, "text-anchor": "middle" }, ax); t.textContent = e === 0 ? "1" : pow10(e); }
  el("line", { x1: chart.x(0), x2: chart.x(5), y1: chart.y(chart.ymin), y2: chart.y(chart.ymin), class: "base" }, ax);
  const xt = el("text", { x: chart.x(2.5), y: chart.h - 2, "text-anchor": "middle", class: "title" }, ax); xt.textContent = "rounds (each round: one gradient per worker + gossip)";
  el("line", { x1: chart.x(5), x2: chart.x(5), y1: chart.y(chart.ymax), y2: chart.y(chart.ymin), class: "finish" }, svg);
  const fl = el("text", { x: chart.x(5) + 4, y: chart.y(chart.ymax) + 10, class: "finish-label" }, svg); fl.textContent = "finish";
  chart.cursor = el("line", { class: "cursor", y1: chart.y(chart.ymax), y2: chart.y(chart.ymin), x1: chart.x(0), x2: chart.x(0) }, svg);
  const defs = el("defs", {}, svg), clip = el("clipPath", { id: "fanclip" }, defs);
  chart.fanClip = el("rect", { x: 0, y: 0, width: 0, height: chart.h }, clip);
  chart.fanG = el("g", { class: "fan", "clip-path": "url(#fanclip)" }, svg); chart.fanKey = null;
  chart.key = el("text", { x: chart.x(0) + 8, y: chart.y(chart.ymin) - 8, class: "chartkey" }, svg);
  chart.paths = {}; chart.labels = {};
  for (const m of METHODS) {
    chart.paths[m.id] = el("path", { class: "series", stroke: m.color, "stroke-width": m.width }, svg);
    chart.labels[m.id] = el("text", { class: "endlabel" }, svg);
  }
  chart.hover = el("line", { class: "cursor", "stroke-dasharray": "2 3", visibility: "hidden" }, svg);
}
function framesUpTo(method, step) {
  const fr = state.frames[method] || []; let lo = 0, hi = fr.length - 1, best = -1;
  while (lo <= hi) { const mid = (lo + hi) >> 1; if (fr[mid].step <= step) { best = mid; lo = mid + 1; } else hi = mid - 1; }
  return best;
}
const clampLog = (e) => Math.max(chart.ymin, Math.min(chart.ymax, Math.log10(Math.max(e, 1e-300))));
function fanShown(id) {
  const fan = (state.fan && state.fan[id]) || []; const r = state.results[id];
  if (r && r.rate !== null && r.rate !== undefined) return fan.filter((c) => c.block === r.block && c.rate !== r.rate);
  if (id === "dda" && fan.length) {  // still tuning B: show the block length that is best so far
    let best = null; for (const c of fan) if (c.final_error !== null && (!best || c.final_error < best.final_error)) best = c;
    return best ? fan.filter((c) => c.block === best.block) : fan;
  }
  return fan;
}
function drawFan(fraction, mode) {
  // mode: "tuning" (lines appear as they are computed), "replay" (faint backdrop), "results".
  // Paths are rebuilt only when the candidate set changes; fraction < 1 sweeps them in from the left.
  if (!chart.fanG) return;
  const count = METHODS.reduce((a, m) => a + ((state.fan && state.fan[m.id]) || []).length, 0);
  const key = `${count}:${Object.keys(state.results).length}`;
  if (chart.fanKey !== key) {
    chart.fanKey = key; chart.fanG.innerHTML = "";
    for (const m of METHODS) for (const c of fanShown(m.id)) {
      const cv = c.curve; let d = "";
      for (let k = 0; k < cv.steps.length; k++) {
        const e = cv.error[k]; if (e === null) break;
        d += (d ? "L" : "M") + chart.x(Math.log10(Math.max(1, cv.steps[k]))).toFixed(1) + "," + chart.y(clampLog(e)).toFixed(1);
      }
      if (d) el("path", { d, class: "fanline", stroke: m.color }, chart.fanG);
    }
  }
  chart.fanClip.setAttribute("width", Math.max(0, chart.x(0) + fraction * (chart.w - chart.x(0))));
  chart.fanG.setAttribute("class", "fan " + mode);
  const shown = METHODS.some((m) => fanShown(m.id).length);
  const phone = window.matchMedia("(max-width: 760px), (max-height: 500px)").matches;  // same test as the phone CSS
  chart.key.textContent = !shown ? "" : phone ? (mode === "tuning" ? "each line: one step size η tried" : "thin: step sizes tried · thick: best")
    : mode === "tuning" ? (state.cached ? "Tuned when the demo started: every line is one step size η, run for the full budget" : "Tuning: every line is one step size η, run for the full budget")
    : "thin: other step sizes tried · thick: the best one (shown in the networks)";
}
function rateText(r) { return r === null || r === undefined ? "" : sci(r, 1); }
function drawCurves(cursorLog) {
  const step = cursorLog >= 5 ? ROUNDS : 10 ** cursorLog;
  const ends = [];
  for (const m of METHODS) {
    const fr = state.frames[m.id] || []; const last = framesUpTo(m.id, step);
    let d = "", lastPt = null, broke = false;
    for (let k = 0; k <= last; k++) {
      const f = fr[k]; if (f.error === null) { broke = true; break; }
      const x = chart.x(Math.log10(Math.max(1, f.step))), y = chart.y(Math.max(chart.ymin, Math.min(chart.ymax, Math.log10(Math.max(f.error, 1e-300)))));
      d += (d ? "L" : "M") + x.toFixed(1) + "," + y.toFixed(1); lastPt = [x, y, f.error];
    }
    chart.paths[m.id].setAttribute("d", d);
    const lab = chart.labels[m.id];
    const failed = broke || (state.results[m.id] && state.results[m.id].final_error === null && cursorLog >= 5);
    const r = state.results[m.id];
    if (lastPt) ends.push({ m, x: lastPt[0], y: lastPt[1], text: m.name + (failed ? " ✕ diverged" : ""), sub: !failed && r && r.rate ? `η = ${rateText(r.rate)}` : "" }); else lab.textContent = "";
  }
  ends.sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) { const gap = ends[i - 1].sub ? 30 : 16; if (ends[i].y - ends[i - 1].y < gap) ends[i].y = ends[i - 1].y + gap; }
  for (const e of ends) {
    const lab = chart.labels[e.m.id]; lab.textContent = ""; lab.setAttribute("y", e.y + 5);
    el("tspan", { x: e.x + 6 }, lab).textContent = e.text;
    if (e.sub) el("tspan", { x: e.x + 6, dy: "1.05em", class: "sublabel" }, lab).textContent = e.sub;
  }
  chart.cursor.setAttribute("x1", chart.x(cursorLog)); chart.cursor.setAttribute("x2", chart.x(cursorLog));
}
function setupHover() {
  const svg = $("chart"), tip = $("tip");
  svg.addEventListener("mousemove", (ev) => {
    if (state.phase === "idle") return;
    const box = svg.getBoundingClientRect(); const x = ev.clientX - box.left;
    const lg = Math.max(0, Math.min(state.cursorLog, ((x - chart.pad.l) / (chart.w - chart.pad.l - chart.pad.r)) * 5));
    if (x < chart.pad.l || x > chart.w - chart.pad.r) { tip.style.display = "none"; chart.hover.setAttribute("visibility", "hidden"); return; }
    const step = 10 ** lg; let html = `<b>round ${roundsText(step)}</b>`;
    for (const m of METHODS) { const k = framesUpTo(m.id, step); if (k >= 0) html += `<br><i style="background:${m.color}"></i>${m.name}: ${sci(state.frames[m.id][k].error)}`; }
    tip.innerHTML = html; tip.style.display = "block";
    tip.style.left = Math.min(x + 14, box.width - 170) + "px"; tip.style.top = "10px";
    chart.hover.setAttribute("x1", chart.x(lg)); chart.hover.setAttribute("x2", chart.x(lg));
    chart.hover.setAttribute("y1", chart.y(chart.ymax)); chart.hover.setAttribute("y2", chart.y(chart.ymin)); chart.hover.setAttribute("visibility", "visible");
  });
  svg.addEventListener("mouseleave", () => { tip.style.display = "none"; chart.hover && chart.hover.setAttribute("visibility", "hidden"); });
}

/* ------------------------------------------------------------------ side card */
function sideIdle() {
  $("sideTitle").textContent = "What you are looking at";
  $("sideBody").innerHTML = `<ul class="explain">
    <li><b>${state.s.workers} workers</b> (dots) jointly fit one model. Each sees only its own data and noisy gradients.</li>
    <li>Lines are links: workers can only <b>gossip</b> (average) with their neighbours. No central server.</li>
    <li>Three algorithms run on the <b>same</b> network, data and noise, for the same budget: 100,000 rounds.</li>
    <li><b>DDA-SGD</b> (ours) accelerates both the optimization and the gossip, using a one-step-delayed query point.</li>
  </ul>`;
}
function sideRunning() {
  $("sideTitle").textContent = "Running";
  const plan = state.plan || {}; const dda = plan.dda || {};
  const live = plan.mode === "live";
  $("sideBody").innerHTML = `<ul class="explain">
    <li><b>Tuning first:</b> ${live ? "this setting is not in the paper, so " : ""}each method's step size is tuned on this run (same grid for all), then the best run is shown.</li>
    <li>DDA-SGD block length <b>B = ${dda.blocks && dda.blocks.length === 1 ? dda.blocks[0] : "tuned"}</b>: B gradients per worker are averaged while B gossip rounds sync the workers.</li>
    <li>Watch the colours: pale means the workers agree.</li></ul>`;
}
function sideResults() {
  const res = state.results; const dda = res.dda || {};
  $("sideTitle").textContent = "Final result after 100,000 rounds";
  const finals = METHODS.map((m) => ({ m, e: res[m.id] ? res[m.id].final_error : null }));
  const ok = finals.filter((f) => f.e !== null);
  const init = state.info ? state.info.problem.initial_error : 50;
  const lo = Math.min(...ok.map((f) => Math.log10(f.e)), -1), hi = Math.log10(init);
  const others = finals.filter((f) => !f.m.ours);
  let headline;
  const ddaBest = dda.final_error !== null && others.every((f) => f.e === null || dda.final_error < f.e);
  if (ddaBest) {
    const parts = others.filter((f) => f.e !== null).map((f) => `${times(f.e / dda.final_error)}× lower than ${f.m.name}`);
    headline = `<div class="headline">DDA-SGD error: ${parts.join(", ")}.</div>`;
  } else {
    const why = dda.final_error === null ? `DDA-SGD diverged: with B=${dda.block}, gossip cannot sync the workers before each accelerated step, so the error blows up. Theory asks for B ≈ ${state.info ? state.info.theorem_block.toLocaleString("en-US") : "?"}; the paper's tuned values are a few hundred.` :
      `Here DDA-SGD is not the most accurate. This setting is outside the paper's experiments; the block length (B=${dda.block}) or step size may not suit this network (theory asks for B ≈ ${state.info ? state.info.theorem_block.toLocaleString("en-US") : "?"}).`;
    headline = `<div class="headline warn">${why}</div>`;
  }
  let rows = "";
  for (const f of finals) {
    const w = f.e === null ? 0 : Math.max(2, 100 * (hi - Math.log10(f.e)) / (hi - lo));
    const r = res[f.m.id] || {};
    const params = `η=${r.rate}` + (f.m.id === "dda" ? `, B=${r.block}, ${r.schedule === "theorem" ? "theorem schedule" : "constant momenta"}` : "");
    const pe = state.plan && state.plan[f.m.id] && state.plan[f.m.id].paper_error;
    rows += `<div class="name"><span class="swatch" style="display:inline-block;width:.8em;height:.3em;border-radius:2px;background:${f.m.color}"></span>${f.m.name}</div>
      <div class="track"><i style="width:${w}%;background:${f.m.color}"></i></div><div class="val">${sci(f.e)}</div>
      <div class="paper">${params}${pe && state.plan.mode === "paper" ? ` · paper, mean of 3 seeds: ${sci(pe)}` : ""}</div>`;
  }
  $("sideBody").innerHTML = `${headline}<div class="score">${rows}</div>
    <svg id="scaling" role="img" aria-label="Paper: final error versus number of workers"></svg>
    <div class="small" id="scalingNote"></div>`;
  drawScaling();
}
function drawScaling() {
  const svg = $("scaling"); if (!svg || !state.paper) return;
  const box = svg.getBoundingClientRect(); const W = Math.max(220, box.width), H = Math.max(100, box.height);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const fam = state.s.preset === "torus" ? "torus_unique" : "ring";
  const near = (v) => (Math.abs(Math.log10(v)) < Math.abs(Math.log10(v / 10)) ? 1 : 10);
  const s2 = near(state.s.sigma2), z2 = near(state.s.zeta2);
  const Ms = [4, 9, 25, 49, 100];
  const series = [["dsgd", "D-SGD", "#a87b2a", ""], ["dat_sgd", "DAT-SGD", "#1d8fb8", ""], ["dda_constant", "DDA-SGD const.", "#b03a66", ""], ["dda_theorem", "DDA-SGD thm.", "#b03a66", "5 4"]];
  const val = (meth, M) => { const c = state.paper.configs.find((c) => c.method === meth && c.topology === fam && c.workers === M && c.noise_variance === s2 && c.heterogeneity_variance === z2); return c ? c.mean_final_error : null; };
  const all = []; series.forEach(([id]) => Ms.forEach((M) => { const v = val(id, M); if (v) all.push(Math.log10(v)); }));
  const y0 = Math.floor(Math.min(...all)), y1 = Math.ceil(Math.max(...all));
  const pl = 42, pr = 14, pt = 8, pb = 22;
  const X = (M) => pl + (Math.log(M) - Math.log(4)) / (Math.log(100) - Math.log(4)) * (W - pl - pr);
  const Y = (lg) => pt + (y1 - lg) / (y1 - y0) * (H - pt - pb);
  const ax = el("g", { class: "axis" }, svg);
  for (let e = y0; e <= y1; e += Math.max(1, Math.round((y1 - y0) / 4))) { el("line", { x1: pl, x2: W - pr, y1: Y(e), y2: Y(e) }, ax); el("text", { x: pl - 5, y: Y(e) + 4, "text-anchor": "end" }, ax).textContent = pow10(e); }
  Ms.forEach((M) => (el("text", { x: X(M), y: H - 6, "text-anchor": "middle" }, ax).textContent = M));
  for (const [id, name, color, dash] of series) {
    let d = ""; let last = null;
    Ms.forEach((M) => { const v = val(id, M); if (v) { d += (d ? "L" : "M") + X(M).toFixed(1) + "," + Y(Math.log10(v)).toFixed(1); last = [X(M), Y(Math.log10(v))]; } });
    el("path", { d, class: "series", stroke: color, "stroke-width": id.startsWith("dda") ? 2.6 : 2, "stroke-dasharray": dash }, svg);
    Ms.forEach((M) => { const v = val(id, M); if (v) el("circle", { cx: X(M), cy: Y(Math.log10(v)), r: 3, fill: color, stroke: "#fff", "stroke-width": 1.5 }, svg); });
  }
  const r = state.results.dda;
  if (r && r.final_error && Ms.includes(state.s.workers) && !state.s.edited && (state.s.preset === "ring" || state.s.preset === "torus")) {
    el("circle", { cx: X(state.s.workers), cy: Y(Math.log10(r.final_error)), r: 6.5, fill: "none", stroke: "#111", "stroke-width": 2 }, svg);
  }
  const famLabel = fam === "ring" ? "ring" : "torus";
  const best = Ms.map((M) => Math.min(val("dda_constant", M) || Infinity, val("dda_theorem", M) || Infinity));
  const peak = best.indexOf(Math.min(...best));
  const trend = peak === Ms.length - 1
    ? "DDA-SGD keeps improving as workers are added (4 → 100)."
    : `DDA-SGD improves up to ${Ms[peak]} workers; beyond that, slow mixing on this network dominates.`;
  $("scalingNote").innerHTML = `<div class="slegend">${series.map(([, name, color, dash]) => `<span><i style="border-color:${color};${dash ? "border-top-style:dashed" : ""}"></i>${name}</span>`).join("")}</div>Paper, final error vs workers (${famLabel}, σ²=${s2}, ζ²=${z2}, 3 seeds). ${trend} ${r && Ms.includes(state.s.workers) && !state.s.edited && (state.s.preset === "ring" || state.s.preset === "torus") ? "◯ = this run." : ""}`;
}

/* ------------------------------------------------------------------ settings UI */
function chips(host, items, current, onPick) {
  host.innerHTML = "";
  for (const it of items) {
    const b = document.createElement("button"); b.className = "chip" + (String(it.value) === String(current) ? " active" : "");
    b.textContent = it.label; b.addEventListener("click", () => onPick(it.value)); host.appendChild(b);
  }
}
function renderSettings() {
  const s = state.s;
  chips($("presetRow"), GRAPHS.map((g) => ({ value: g.id, label: g.label + (g.paper ? "" : " *") })), s.preset, (v) => { applySettings({ preset: v, workers: snapWorkers(v, s.workers) }); });
  $("presetNote").textContent = (GRAPHS.find((g) => g.id === s.preset).paper ? "Used in the paper." : "* Not in the paper (exploratory): gossip weights 1/(1+max degree), which equal the paper's 1/3 and 1/5 on ring and torus.") + (s.edited ? " Links edited." : "");
  $("nodes").value = s.workers; $("nodesVal").textContent = s.workers;
  $("nodes").step = s.preset === "torus" ? 1 : 1;
  chips($("sigmaRow"), VARIANCES.map((v) => ({ value: v, label: String(v) })), s.sigma2, (v) => applySettings({ sigma2: v }, true));
  chips($("zetaRow"), VARIANCES.map((v) => ({ value: v, label: String(v) })), s.zeta2, (v) => applySettings({ zeta2: v }, true));
  chips($("seedRow"), [0, 1, 2].map((v) => ({ value: v, label: "seed " + v })), s.seed, (v) => applySettings({ seed: v }, true));
  chips($("schedRow"), [{ value: "auto", label: "Auto (paper's better)" }, { value: "constant", label: "Constant momenta" }, { value: "theorem", label: "Theorem schedule" }], s.schedule, (v) => applySettings({ schedule: v }, true));
  const sel = $("blockSel"); sel.innerHTML = `<option value="auto">Auto (tuned)</option>` + BLOCKS.map((b) => `<option value="${b}">${b}</option>`).join(""); sel.value = String(s.block);
  $("editBtn").classList.toggle("active", state.editing);
  for (const p of PRESETS) p.btn && p.btn.classList.toggle("active", matchesPreset(p));
}
function matchesPreset(p) { const s = state.s; return !s.edited && Object.entries(p.s).every(([k, v]) => s[k] === v); }
function renderReadouts() {
  const info = state.info; const s = state.s;
  if (!info) return;
  const pr = info.problem || {};
  const fix = (v, d) => (v === undefined || v === null ? "—" : v.toFixed(d));
  const rows = [
    ["Spectral gap ρ", info.spectral_gap === undefined ? "—" : info.connected ? info.spectral_gap.toPrecision(3) : "0 (disconnected)"],
    ["L (largest local smoothness)", fix(pr.L_local, 0)],
    ["R = ‖x₀ − x*‖", fix(pr.R, 2)],
    ["ζ⋆ (gradient heterogeneity at x*)", fix(pr.zeta_star, 1)],
    ["Samples N = 10⁵ · M", (info.samples || 100000 * state.s.workers).toLocaleString("en-US")],
    ["Theorem 1's B (log factor = 1 as in the paper's table)", info.theorem_block ? info.theorem_block.toLocaleString("en-US") : "—"],
  ];
  $("readouts").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  const plan = info.plan;
  let html = "";
  if (info.staticMissing) html = `<div class="warnbox">This web version replays runs precomputed with the paper's code: the five presets (keys 1–5) with seeds 0–2. To try other settings, run the demo locally (see the README in the repository).</div>`;
  else if (!info.connected) html = `<div class="warnbox">The network is disconnected: some workers can never share information. Add links to play.</div>`;
  else if (plan) {
    html = `<p>${plan.source}</p>`;
    if (plan.dda && plan.dda.warning) html += `<div class="warnbox">${plan.dda.warning}</div>`;
    if (plan.mode !== "live") html += `<p>Step sizes η — tuned on this run. DDA-SGD with B=${plan.dda.blocks[0]} (${plan.dda.schedule === "theorem" ? "theorem schedule" : "constant momenta"}).</p>`;
  }
  $("planBox").innerHTML = html;
  $("badge").className = "badge " + (info.paper_setting ? "paper" : "explore");
  $("badge").textContent = info.paper_setting ? "Paper setting" : "Exploratory setting";
  $("srcLine").textContent = `${s.preset}${s.edited ? " (edited)" : ""} · ${s.workers} workers · σ²=${s.sigma2} · ζ²=${s.zeta2} · seed ${s.seed} · ρ=${info.spectral_gap === undefined ? "—" : info.connected ? info.spectral_gap.toPrecision(2) : 0}` +
    (plan ? (plan.mode === "paper" ? " · B as selected in the paper, step sizes tuned on this run" : plan.mode === "live" ? " · tuned live on this run" : " · B borrowed from the nearest paper setting, step sizes tuned on this run") : "");
  const canPlay = info.connected && !info.staticMissing;
  $("playBtn").disabled = !canPlay && state.phase === "idle"; $("bigPlay").disabled = !canPlay;
}
let inspectTimer = 0, inspectSeq = 0;
function settingsChanged() {
  renderSettings();
  clearTimeout(inspectTimer);
  inspectTimer = setTimeout(async () => {
    const seq = ++inspectSeq;
    try {
      const info = state.static ? await staticInspect() : await api("/api/inspect", payload());
      if (seq === inspectSeq) { state.info = info; renderReadouts(); if (state.phase === "idle") sideIdle(); }
    } catch (e) { $("planBox").innerHTML = `<div class="warnbox">${e.message}</div>`; }
  }, 120);
}
function applySettings(patch, keepGraph = false) {
  stopRun(true);
  const s = state.s; Object.assign(s, patch);
  if (!keepGraph || patch.seed !== undefined && s.preset === "random") { s.edited = false; state.layout = buildLayout(s.preset, s.workers, s.seed); state.selected = null; drawNetworks(); }
  settingsChanged();
}
function payload() { return { ...state.s, edges: edgeList() }; }

/* ------------------------------------------------------------------ static page (no server) */
// Without the local server (e.g. on GitHub Pages) the page replays the runs stored in
// data/presets/ by the server: same files, same format as a live job's results.
async function detectServer() {
  try { const r = await fetch("/api/health", { cache: "no-store" }); state.static = !r.ok || !(await r.json()).ok; }
  catch (e) { state.static = true; }
  if (state.static) {
    try { state.manifest = await (await fetch("data/presets/manifest.json", { cache: "no-store" })).json(); }
    catch (e) { state.manifest = { presets: {} }; }
    const sub = document.querySelector(".brand .subtitle");
    if (sub) sub.textContent = "decentralized SGD, replayed in your browser";
    const hint = document.querySelector("#idle .hint");
    if (hint) hint.textContent = "Every number was computed by the paper's code; run the demo locally to compute new settings live.";
  }
}
function staticEntry() {
  const s = state.s;
  if (s.edited || s.schedule !== "auto" || String(s.block) !== "auto") return null;
  for (const e of Object.values((state.manifest && state.manifest.presets) || {})) {
    const t = e.settings;
    if (t.preset === s.preset && t.workers === s.workers && t.sigma2 === s.sigma2 && t.zeta2 === s.zeta2 && t.seed === s.seed) return e;
  }
  return null;
}
async function staticRecord(entry) {
  state.recordCache = state.recordCache || {};
  if (state.recordCache[entry.file]) return state.recordCache[entry.file];
  const bytes = new Uint8Array(await (await fetch("data/presets/" + entry.file)).arrayBuffer());
  let text;
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {  // gzip (served as raw bytes)
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    text = await new Response(stream).text();
  } else text = new TextDecoder().decode(bytes);  // a host already decompressed it
  const record = JSON.parse(text);
  state.recordCache = { [entry.file]: record };  // keep only the latest (they are large)
  return record;
}
async function staticInspect() {
  const entry = staticEntry();
  if (!entry) return { connected: connected(state.s.workers, edgeList()), staticMissing: true, paper_setting: false, plan: null };
  return (await staticRecord(entry)).info;
}
async function staticRun() {
  const record = await staticRecord(staticEntry());
  state.staticData = record.data;
  return { job: 1, plan: record.plan, cached: true };
}
function staticFill() {
  for (const m of METHODS) {
    const e = state.staticData[m.id];
    state.results[m.id] = e.result; state.fan[m.id] = e.fan.slice(); state.tasks[m.id] = e.tasks;
    state.frames[m.id] = e.frames.filter((f) => f.kind !== "spot"); state.spot[m.id] = e.frames.filter((f) => f.kind === "spot");
    state.status[m.id] = "done"; state.progress[m.id] = 1;
  }
}

/* ------------------------------------------------------------------ run control */
async function api(path, body) {
  const res = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const data = await res.json(); if (!res.ok) throw new Error(data.error || res.statusText); return data;
}
async function play() {
  if (state.phase === "running") { state.playing = !state.playing; updatePlayBtn(); return; }
  if (state.phase === "results") { resetView(); }
  if (state.info && !state.info.connected) return;
  closeDrawer(); state.editing = false; state.selected = null; markSelected();
  try {
    const { job, plan, cached } = state.static ? await staticRun() : await api("/api/run", payload());
    Object.assign(state, { phase: "running", job, plan, fan: { dsgd: [], dat_sgd: [], dda: [] }, tasks: {}, tuned: false, cached: !!cached, revealStart: null, frames: { dsgd: [], dat_sgd: [], dda: [] }, spot: { dsgd: [], dat_sgd: [], dda: [] }, received: { dsgd: 0, dat_sgd: 0, dda: 0 }, slowStart: null, status: {}, results: {}, progress: {}, v: 0, cursorLog: 0, playing: true, lastTick: performance.now() });
    $("idle").classList.add("hidden");
    for (const m of METHODS) { panels[m.id].err.textContent = "—"; panels[m.id].block.textContent = ""; paintNodes(m.id, null); panels[m.id].svg.classList.add("gossiping"); }
    drawChartFrame(); sideRunning(); updatePlayBtn();
    if (state.static) staticFill(); else poll(job);
  } catch (e) { alert(e.message); }
}
async function poll(job) {
  while (state.job === job && state.phase !== "idle") {
    const q = METHODS.map((m) => `${m.id}=${state.received[m.id] || 0}&fan_${m.id}=${state.fan[m.id].length}`).join("&");
    try {
      const snap = await api(`/api/job/${job}?${q}`);
      if (state.job !== job) return;
      for (const m of METHODS) {
        const e = snap.methods[m.id];
        if (e.result && e.result.frames === undefined && !state.results[m.id]) state.results[m.id] = e.result;
        if (e.status === "done" && state.received[m.id] === 0 && e.frames.length === e.total_frames) { state.frames[m.id] = []; state.spot[m.id] = []; }
        state.received[m.id] += e.frames.length;
        for (const f of e.frames) (f.kind === "spot" ? state.spot[m.id] : state.frames[m.id]).push(f);
        state.fan[m.id].push(...e.fan); state.tasks[m.id] = e.tasks;
        state.status[m.id] = e.status; state.progress[m.id] = e.progress;
        if (e.status === "error") { console.error(e.error); $("computeLabel").textContent = "error: " + e.error.split("\n")[0]; }
      }
      if (METHODS.every((m) => ["done", "error", "cancelled"].includes(state.status[m.id]))) return;
    } catch (e) { $("computeLabel").textContent = "server not reachable"; }
    await new Promise((r) => setTimeout(r, 150));
  }
}
function stopRun(silent) {
  if (state.phase === "running" || state.phase === "results") {
    if (state.phase === "running" && !state.static) fetch("/api/cancel", { method: "POST" }).catch(() => {});
    resetView(silent);
  }
}
function resetView() {
  Object.assign(state, { phase: "idle", job: null, playing: false, frames: {}, fan: {}, results: {}, v: 0, cursorLog: 0 });
  for (const m of METHODS) { panels[m.id].err.textContent = "—"; panels[m.id].block.textContent = ""; paintNodes(m.id, null); panels[m.id].svg.classList.remove("gossiping"); panels[m.id].art.classList.remove("spot"); }
  $("idle").classList.remove("hidden"); drawChartFrame(); sideIdle(); setCaption(null); updatePlayBtn();
  $("roundLabel").textContent = "round 0 of 100,000"; $("computeBar").style.width = "0"; $("computeLabel").textContent = "ready";
}
function updatePlayBtn() {
  const b = $("playBtn");
  b.textContent = state.phase === "running" ? (state.playing ? "❚❚ Pause" : "▶ Resume") : state.phase === "results" ? "▶ Play again" : "▶ Play";
}
function setCaption(text, spot) {
  const c = $("caption");
  if (!text) c.classList.add("off"); else { c.textContent = text; c.classList.remove("off"); }
  document.querySelector(".top").classList.toggle("captioned", !!text);
  for (const m of METHODS) panels[m.id].art.classList.toggle("spot", !!text && spot === m.id);
}
function vToLog(v) {
  for (let i = 1; i < PLAY_KNOTS.length; i++) { const [v0, l0] = PLAY_KNOTS[i - 1], [v1, l1] = PLAY_KNOTS[i]; if (v <= v1) return l0 + (l1 - l0) * (v - v0) / (v1 - v0); }
  return 5;
}
function logToV(lg) {
  for (let i = 1; i < PLAY_KNOTS.length; i++) { const [v0, l0] = PLAY_KNOTS[i - 1], [v1, l1] = PLAY_KNOTS[i]; if (lg <= l1) return v0 + (v1 - v0) * (lg - l0) / (l1 - l0); }
  return PLAY_KNOTS[PLAY_KNOTS.length - 1][0];
}
function tick(now) {
  const dt = Math.min(0.1, (now - state.lastTick) / 1000); state.lastTick = now;
  if (state.phase === "running") {
    // how far the computation has got (never play ahead of computed data)
    let avail = 5;
    for (const m of METHODS) {
      if (state.status[m.id] === "done" || state.status[m.id] === "error") continue;
      const fr = state.frames[m.id]; const last = fr.length ? fr[fr.length - 1].step : 0;
      avail = Math.min(avail, Math.log10(Math.max(1, last)));
      if (!fr.length) avail = -1;
    }
    const computed = METHODS.every((m) => ["done", "error"].includes(state.status[m.id]));
    if (computed && state.cached && state.revealStart === null) state.revealStart = now;
    const reveal = state.cached && state.revealStart !== null ? Math.min(1, (now - state.revealStart) / REVEAL_MS) : 1;
    const tuning = !computed || reveal < 1;
    if (state.playing && avail >= 0 && !tuning) state.v = Math.min(state.v + dt, logToV(avail));
    state.cursorLog = Math.max(0, vToLog(state.v));
    if (avail < 0) state.cursorLog = 0;
    if (state.cursorLog > 5 - 1e-6) state.cursorLog = 5;
    const step = state.cursorLog <= 0 ? 0 : state.cursorLog >= 5 ? ROUNDS : 10 ** state.cursorLog;
    drawFan(computed ? reveal : 1, tuning ? "tuning" : "replay");
    if (tuning) {  // nothing is replayed until every method is tuned
      for (const m of METHODS) { chart.paths[m.id].setAttribute("d", ""); chart.labels[m.id].textContent = ""; }
    } else { state.tuned = true; drawCurves(state.cursorLog); }
    const B = state.results.dda ? state.results.dda.block : (state.plan.dda.blocks.length === 1 ? state.plan.dda.blocks[0] : null);
    const spot = state.spot.dda || [];
    const slow = spot.length > 2 && state.cursorLog >= 1.7 && state.cursorLog < 3.7;
    if (slow && state.slowStart === null) state.slowStart = now;
    for (const m of METHODS) {
      if (tuning) continue;
      const k = framesUpTo(m.id, step); const f = k >= 0 ? state.frames[m.id][k] : null;
      if (m.id === "dda" && slow) {
        const i = Math.min(spot.length - 1, Math.floor((now - state.slowStart) / 230));
        const sf = spot[i];
        paintNodes("dda", sf);
        panels.dda.block.innerHTML = `<b>slow motion</b>: inside one block, gossip round ${sf.inner}/${B}`;
        panels.dda.err.textContent = f ? sci(f.error) : "—";
        continue;
      }
      paintNodes(m.id, f); panels[m.id].err.textContent = f ? sci(f.error) : "—";
      if (m.id === "dda" && f && f.block !== undefined && B) {
        panels.dda.block.innerHTML = f.step === 0 ? `first block: collecting ${B} gradients…` : `update <b>${f.block}</b>/${ROUNDS / B - 1} · B=${B}`;
      }
    }
    const prog = METHODS.reduce((a, m) => a + (state.progress[m.id] || 0), 0) / 3;
    $("computeBar").style.width = (100 * prog).toFixed(0) + "%";
    $("computeLabel").textContent = prog >= 1 ? "computed" : "tuning + computing " + Math.round(100 * prog) + "%";
    $("roundLabel").textContent = `round ${roundsText(step)} of 100,000`;
    if (state.mode === "story") {
      const cap = STORY.find((c) => state.cursorLog < c.until) || STORY[STORY.length - 1];
      setCaption(cap.text, cap.spot);
    }
    const allDone = METHODS.every((m) => ["done", "error"].includes(state.status[m.id]));
    if (state.cursorLog >= 5 - 1e-9 && allDone) finish();
  }
  requestAnimationFrame(tick);
}
function finish() {
  state.phase = "results"; state.playing = false;
  for (const m of METHODS) {  // show the exact final state in every panel
    const k = framesUpTo(m.id, ROUNDS); const f = k >= 0 ? state.frames[m.id][k] : null;
    paintNodes(m.id, f); const r = state.results[m.id]; panels[m.id].err.textContent = sci(r ? r.final_error : f && f.error);
    if (m.id === "dda" && f && r && r.block && f.step > 0) panels.dda.block.innerHTML = `update <b>${f.block}</b>/${ROUNDS / r.block - 1} · B=${r.block}`;
  }
  for (const m of METHODS) panels[m.id].svg.classList.remove("gossiping");
  drawFan(1, "results"); drawCurves(5);
  for (const m of METHODS) chart.paths[m.id].style.strokeWidth = (m.width * 1.6).toFixed(1);  // final best runs in bold
  sideResults(); updatePlayBtn();
  setCaption(state.mode === "story" ? "Same budget, same network: DDA-SGD ends closest to the answer." : null);
  if (state.mode === "story") { const r = state.results; const ok = r.dda && r.dda.final_error !== null && ["dsgd", "dat_sgd"].every((k) => !r[k] || r[k].final_error === null || r.dda.final_error < r[k].final_error); if (!ok) setCaption(null); }
  bumpIdle();
}
function bumpIdle() {
  clearTimeout(state.idleTimer);
  if (state.phase === "results" && state.mode === "story") state.idleTimer = setTimeout(() => resetView(), 90000);
}

/* ------------------------------------------------------------------ drawer / mode */
function openDrawer() { $("drawer").classList.add("open"); }
function closeDrawer() { $("drawer").classList.remove("open"); state.editing = false; state.selected = null; drawNetworks(); renderSettings(); }
function setMode(mode) {
  state.mode = mode;
  for (const b of $("modeSeg").querySelectorAll("button")) b.classList.toggle("on", b.dataset.mode === mode);
  if (mode === "explore") openDrawer(); else { closeDrawer(); setCaption(null); }
}
function loadPreset(p) { setMode(state.mode); state.s.edited = false; applySettings({ ...p.s, seed: state.s.seed }); }

/* ------------------------------------------------------------------ init */
function init() {
  buildPanels();
  const host = $("presets");
  for (const p of PRESETS) { const b = document.createElement("button"); b.className = "chip"; b.innerHTML = `<kbd>${p.key}</kbd>${p.label}`; b.addEventListener("click", () => loadPreset(p)); host.appendChild(b); p.btn = b; }
  $("playBtn").addEventListener("click", play); $("bigPlay").addEventListener("click", play);
  $("resetBtn").addEventListener("click", () => stopRun());
  $("settingsBtn").addEventListener("click", () => ($("drawer").classList.contains("open") ? closeDrawer() : openDrawer()));
  $("closeDrawer").addEventListener("click", closeDrawer);
  for (const b of $("modeSeg").querySelectorAll("button")) b.addEventListener("click", () => setMode(b.dataset.mode));
  $("nodes").addEventListener("input", (e) => { const n = snapWorkers(state.s.preset, +e.target.value); $("nodesVal").textContent = n; });
  $("nodes").addEventListener("change", (e) => applySettings({ workers: snapWorkers(state.s.preset, +e.target.value) }));
  $("editBtn").addEventListener("click", () => { if (state.phase !== "idle") stopRun(); state.editing = !state.editing; state.selected = null; drawNetworks(); renderSettings(); });
  $("restoreBtn").addEventListener("click", () => applySettings({}));
  $("blockSel").addEventListener("change", (e) => applySettings({ block: e.target.value === "auto" ? "auto" : +e.target.value }, true));
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    bumpIdle();
    if (e.code === "Space") { e.preventDefault(); play(); }
    else if (e.key === "r" || e.key === "R") stopRun();
    else if (e.key === "s" || e.key === "S") setMode(state.mode === "story" ? "explore" : "story");
    else if (e.key === "e" || e.key === "E") ($("drawer").classList.contains("open") ? closeDrawer() : openDrawer());
    else if (e.key === "f" || e.key === "F") { if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen().catch(() => {}); }
    else if (e.key === "Escape") closeDrawer();
    else { const p = PRESETS.find((p) => p.key === e.key); if (p) loadPreset(p); }
  });
  document.addEventListener("pointerdown", bumpIdle);
  window.addEventListener("resize", () => { drawChartFrame(); if (state.phase !== "idle") { chart.fanKey = null; drawFan(1, state.phase === "results" ? "results" : "replay"); } drawCurves(state.cursorLog); if (state.phase === "results") drawScaling(); });
  setupHover();
  state.layout = buildLayout(state.s.preset, state.s.workers, state.s.seed);
  drawNetworks(); drawChartFrame(); sideIdle();
  detectServer().then(() => {
    settingsChanged();
    (state.static ? fetch("data/paper_results.json").then((r) => r.json()) : api("/api/paper")).then((p) => (state.paper = p)).catch(() => {});
  });
  requestAnimationFrame((t) => { state.lastTick = t; tick(t); });
}
init();
