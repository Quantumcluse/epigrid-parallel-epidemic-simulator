/* EpiGrid frontend - vanilla JS, no build step. */
"use strict";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const compact = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });
const fmtInt = (n) => (n == null ? "–" : n >= 1e5 ? compact.format(n) : n.toLocaleString("en"));

function hexToRgb(h) { const n = parseInt(h.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
const STATE_VARS = ["--s", "--e", "--i", "--r", "--d", "--empty"];
const PALETTE = STATE_VARS.map((v) => hexToRgb(css(v)));
const SERIES_COLORS = STATE_VARS.slice(0, 5).map(css);
const WORKER_COLORS = ["#5b8cff", "#2fd39a", "#f5b942", "#c9b8ff", "#ff8a65", "#4dd0e1", "#f06292", "#aed581",
                       "#ffd54f", "#9575cd", "#4db6ac", "#e57373"];
const ENGINE_COLORS = { sequential: "#8b97b1", threads: "#f5b942", numba: "#c9b8ff", processes: "#5b8cff",
                        message_passing: "#2fd39a", gpu: "#ff4d5e" };

let META = null;          // /api/engines
let ws = null;
const sim = { ready: false, playing: false, H: 0, W: 0, partition: [], history: [], perf: [], peak: 0, peakDay: 0, lastStep: -1, initializing: false };

function toast(msg, err = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast show" + (err ? " err" : "");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.className = "toast"), err ? 5000 : 2600);
}

/* ------------------------------------------------------------------ tabs */
$$(".tab").forEach((b) => b.addEventListener("click", () => {
  $$(".tab").forEach((x) => x.classList.toggle("active", x === b));
  $$(".page").forEach((p) => p.classList.toggle("hidden", p.id !== "tab-" + b.dataset.tab));
  if (b.dataset.tab === "sim") { drawOverlay(); drawChart(); drawPerf(); }
  if (b.dataset.tab === "bench" && BENCH_LAST) renderBench(BENCH_LAST);
}));

/* ------------------------------------------------------------------ sliders */
function fmtVal(v, fmt, unit = "") {
  if (fmt === "pct") return (v * 100).toFixed(0) + "%";
  if (fmt === "pct1") return (v * 100).toFixed(1) + "%";
  return Number(v).toFixed(Number(fmt)) + unit;
}
let tuneTimer = null;
function buildSliders(defaults) {
  $$(".slider").forEach((el) => {
    const k = el.dataset.key;
    const label = el.textContent;
    el.innerHTML = `<span>${label}</span><span class="val"></span>
      <input type="range" min="${el.dataset.min}" max="${el.dataset.max}" step="${el.dataset.step}" value="${defaults[k]}">`;
    const inp = el.querySelector("input"), val = el.querySelector(".val");
    const show = () => (val.textContent = fmtVal(+inp.value, el.dataset.fmt, el.dataset.unit || ""));
    show();
    inp.addEventListener("input", () => {
      show();
      clearTimeout(tuneTimer);
      tuneTimer = setTimeout(() => sim.ready && send({ type: "tune", params: tunables() }), 120);
    });
  });
}
function tunables() {
  const o = {};
  $$(".slider").forEach((el) => (o[el.dataset.key] = +el.querySelector("input").value));
  return o;
}

/* ------------------------------------------------------------------ setup */
async function loadMeta() {
  META = await (await fetch("/api/engines")).json();
  const sel = $("#engine");
  sel.innerHTML = "";
  for (const e of META.engines) {
    const o = document.createElement("option");
    o.value = e.key;
    o.textContent = e.label + (e.available ? "" : "  (unavailable)");
    o.disabled = !e.available;
    sel.appendChild(o);
  }
  sel.value = META.engines.find((e) => e.key === "processes" && e.available) ? "processes" : "sequential";
  const w = $("#workers");
  w.max = Math.max(2, META.cpu_count * 2);
  w.value = Math.min(4, META.cpu_count);
  $("#workersOut").textContent = w.value;
  $("#bWorkers").value = [...new Set([1, 2, 4, META.cpu_count])].sort((a, b) => a - b).join(", ");
  buildSliders(META.defaults);
  onEngineChange();
  buildBenchEngines();
}
function engineMeta(key) { return META.engines.find((e) => e.key === key); }
function onEngineChange() {
  const e = engineMeta($("#engine").value);
  $("#engineDesc").innerHTML = `<b style="color:var(--text)">${e.concept}</b><br>${e.description}`;
  $("#workers").disabled = !e.parallel;
  $("#workersOut").textContent = e.parallel ? $("#workers").value : "n/a";
}
$("#engine").addEventListener("change", onEngineChange);
$("#workers").addEventListener("input", () => ($("#workersOut").textContent = $("#workers").value));

/* ------------------------------------------------------------------ websocket */
function connect() {
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/sim`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { $("#connDot").className = "dot ok"; $("#connText").textContent = "connected"; };
  ws.onclose = () => {
    $("#connDot").className = "dot bad"; $("#connText").textContent = "disconnected – retrying";
    sim.ready = false; sim.playing = false; setButtons();
    setTimeout(connect, 1500);
  };
  ws.onmessage = (ev) => (typeof ev.data === "string" ? onJson(JSON.parse(ev.data)) : drawFrame(ev.data));
}
function send(o) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(o)); }

function onJson(m) {
  switch (m.type) {
    case "status": toast(m.msg); break;
    case "ready": onReady(m); break;
    case "stats": onStats(m); break;
    case "ended": sim.playing = false; setButtons(); toast(`The epidemic has died out (day ${m.step}).`); break;
    case "paused": sim.playing = false; setButtons(); break;
    case "error":
      toast(m.msg, true);
      if (sim.initializing) { sim.initializing = false; setButtons(); }
      break;
  }
}

function setButtons() {
  const ok = sim.ready && !sim.initializing;
  $("#btnPlay").disabled = !ok;
  $("#btnStep").disabled = !ok;
  $("#btnStep10").disabled = !ok;
  $("#btnPlay").textContent = sim.playing ? "❚❚ Pause" : "▶ Play";
  $("#btnInit").disabled = sim.initializing;
  $("#btnInit").textContent = sim.initializing ? "Starting workers…" : sim.ready ? "Re-initialise" : "Initialise simulation";
}

$("#btnInit").addEventListener("click", () => {
  const size = +$("#size").value;
  const params = { width: size, height: size, seed: +$("#seed").value, n_cities: +$("#n_cities").value,
                   initial_outbreaks: +$("#initial_outbreaks").value, ...tunables() };
  sim.initializing = true; sim.playing = false; setButtons();
  send({ type: "init", engine: $("#engine").value, workers: +$("#workers").value, params });
  send({ type: "speed", spf: +$("#spf").value });
});
$("#btnPlay").addEventListener("click", () => {
  sim.playing = !sim.playing;
  send({ type: sim.playing ? "play" : "pause" });
  setButtons();
});
$("#btnStep").addEventListener("click", () => { sim.playing = false; setButtons(); send({ type: "step", n: 1 }); });
$("#btnStep10").addEventListener("click", () => { sim.playing = false; setButtons(); send({ type: "step", n: 10 }); });
$("#spf").addEventListener("change", () => send({ type: "speed", spf: +$("#spf").value }));
$("#showPart").addEventListener("change", drawOverlay);

function onReady(m) {
  Object.assign(sim, { ready: true, initializing: false, playing: false, H: m.height, W: m.width,
                       partition: m.partition, history: [], perf: [], peak: 0, peakDay: 0, lastStep: -1 });
  const e = engineMeta(m.key);
  $("#mEngine").textContent = e.label;
  $("#mConcept").textContent = e.concept;
  $("#mWorkers").textContent = e.parallel ? m.workers : "n/a";
  $("#mSetup").textContent = m.setup_s + " s";
  $("#emptyState").classList.add("hidden");
  $("#partList").innerHTML = e.parallel
    ? m.partition.map(([a, b], i) => `<span style="border-color:${WORKER_COLORS[i % WORKER_COLORS.length]}">W${i}: rows ${a}–${b - 1}</span>`).join("")
    : "";
  setButtons();
  drawOverlay();
  toast(`${e.label} ready · ${m.width}×${m.height} grid · started in ${m.setup_s}s`);
}

/* ------------------------------------------------------------------ map */
const mapCv = $("#map"), mapCtx = mapCv.getContext("2d");
function drawFrame(buf) {
  const dv = new DataView(buf);
  const h = dv.getUint32(0, true), w = dv.getUint32(4, true);
  const src = new Uint8Array(buf, 8);
  if (mapCv.width !== w || mapCv.height !== h) { mapCv.width = w; mapCv.height = h; }
  const img = mapCtx.createImageData(w, h);
  const d = img.data;
  for (let i = 0, j = 0; i < src.length; i++, j += 4) {
    const c = PALETTE[src[i]] || PALETTE[5];
    d[j] = c[0]; d[j + 1] = c[1]; d[j + 2] = c[2]; d[j + 3] = 255;
  }
  mapCtx.putImageData(img, 0, 0);
}

const ovCv = $("#overlay"), ovCtx = ovCv.getContext("2d");
let ripples = [];
function sizeOverlay() {
  const r = ovCv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  const W = Math.round(r.width * dpr), H = Math.round(r.height * dpr);
  if (ovCv.width !== W || ovCv.height !== H) { ovCv.width = W; ovCv.height = H; }
  return dpr;
}
function drawOverlay() {
  const dpr = sizeOverlay();
  const W = ovCv.width, H = ovCv.height;
  ovCtx.clearRect(0, 0, W, H);
  if (!sim.ready) return;
  if ($("#showPart").checked && sim.partition.length > 1) {
    ovCtx.font = `${11 * dpr}px Segoe UI, sans-serif`;
    sim.partition.forEach(([a, b], i) => {
      const y0 = (a / sim.H) * H, y1 = (b / sim.H) * H, col = WORKER_COLORS[i % WORKER_COLORS.length];
      ovCtx.fillStyle = col;
      ovCtx.fillRect(0, y0, 4 * dpr, y1 - y0);
      if (i > 0) {
        ovCtx.strokeStyle = col; ovCtx.globalAlpha = 0.8; ovCtx.setLineDash([6 * dpr, 5 * dpr]);
        ovCtx.lineWidth = 1.2 * dpr;
        ovCtx.beginPath(); ovCtx.moveTo(0, y0); ovCtx.lineTo(W, y0); ovCtx.stroke();
        ovCtx.setLineDash([]); ovCtx.globalAlpha = 1;
      }
      const label = `W${i}`;
      const tw = ovCtx.measureText(label).width + 10 * dpr;
      ovCtx.fillStyle = "rgba(11,15,23,.78)";
      ovCtx.fillRect(8 * dpr, y0 + 5 * dpr, tw, 17 * dpr);
      ovCtx.fillStyle = col;
      ovCtx.fillText(label, 13 * dpr, y0 + 17.5 * dpr);
    });
  }
  const now = performance.now();
  ripples = ripples.filter((r) => now - r.t < 700);
  for (const r of ripples) {
    const k = (now - r.t) / 700;
    ovCtx.strokeStyle = `rgba(255,77,94,${1 - k})`;
    ovCtx.lineWidth = 2 * dpr;
    ovCtx.beginPath(); ovCtx.arc(r.x * W, r.y * H, (6 + 30 * k) * dpr, 0, Math.PI * 2); ovCtx.stroke();
  }
  if (ripples.length) requestAnimationFrame(drawOverlay);
}
ovCv.addEventListener("click", (ev) => {
  if (!sim.ready) return;
  const r = ovCv.getBoundingClientRect();
  const fx = (ev.clientX - r.left) / r.width, fy = (ev.clientY - r.top) / r.height;
  send({ type: "seed", row: Math.floor(fy * sim.H), col: Math.floor(fx * sim.W), radius: Math.max(4, Math.round(sim.H / 160)) });
  ripples.push({ x: fx, y: fy, t: performance.now() });
  drawOverlay();
});
window.addEventListener("resize", () => { drawOverlay(); drawChart(); drawPerf(); });

/* ------------------------------------------------------------------ stats + charts */
function onStats(m) {
  if (m.step < sim.lastStep) { sim.history = []; sim.perf = []; sim.peak = 0; }
  if (m.step !== sim.lastStep) sim.history.push({ step: m.step, c: m.counts });
  else if (sim.history.length) sim.history[sim.history.length - 1].c = m.counts;
  sim.lastStep = m.step;
  const c = m.counts;
  if (c[2] > sim.peak) { sim.peak = c[2]; sim.peakDay = m.step; }
  $("#dayBadge").textContent = `Day ${m.step}`;
  $("#kInf").textContent = fmtInt(c[2]);
  $("#kCases").textContent = fmtInt(c[3]);
  $("#kDead").textContent = fmtInt(c[4]);
  $("#kPeak").innerHTML = `${fmtInt(sim.peak)}<small style="font-size:11px;color:var(--muted);font-weight:400"> day ${sim.peakDay}</small>`;
  const pop = c[0] + c[1] + c[2] + c[3] + c[4];
  $("#population").textContent = `Population: ${pop.toLocaleString("en")} people on ${(sim.H * sim.W).toLocaleString("en")} cells`;
  if (m.ms_per_step != null) {
    sim.perf.push(m.ms_per_step);
    if (sim.perf.length > 150) sim.perf.shift();
    $("#kMs").textContent = m.ms_per_step < 10 ? m.ms_per_step.toFixed(2) + " ms" : m.ms_per_step.toFixed(1) + " ms";
    $("#kMcells").textContent = m.mcells_per_s.toFixed(0) + " Mc/s";
  }
  drawChart(); drawPerf();
}

function prepCanvas(cv) {
  const dpr = window.devicePixelRatio || 1, r = cv.getBoundingClientRect();
  if (!r.width) return null;
  const W = Math.round(r.width * dpr), H = Math.round(r.height * dpr);
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, cv.width, cv.height);
  return { ctx, W: cv.width, H: cv.height, dpr };
}

function drawChart() {
  const p = prepCanvas($("#chart"));
  if (!p) return;
  const { ctx, W, H, dpr } = p, padL = 30 * dpr, padB = 18 * dpr, padT = 6 * dpr, padR = 6 * dpr;
  const pw = W - padL - padR, ph = H - padT - padB;
  ctx.font = `${10 * dpr}px Segoe UI, sans-serif`;
  ctx.fillStyle = css("--muted"); ctx.strokeStyle = css("--line"); ctx.lineWidth = 1;
  for (const v of [0, 50, 100]) {
    const y = padT + ph * (1 - v / 100);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillText(v + "%", 2 * dpr, y + 3 * dpr);
  }
  const hist = sim.history;
  if (hist.length < 2) return;
  const x0 = hist[0].step, x1 = Math.max(hist[hist.length - 1].step, x0 + 10);
  ctx.fillText(`day ${x1}`, W - padR - 40 * dpr, H - 4 * dpr);
  ctx.fillText(`day ${x0}`, padL, H - 4 * dpr);
  for (let s = 0; s < 5; s++) {
    ctx.strokeStyle = SERIES_COLORS[s];
    ctx.lineWidth = (s === 2 ? 2.2 : 1.5) * dpr;
    ctx.beginPath();
    hist.forEach((h, i) => {
      const pop = h.c[0] + h.c[1] + h.c[2] + h.c[3] + h.c[4] || 1;
      const x = padL + ((h.step - x0) / (x1 - x0)) * pw, y = padT + ph * (1 - h.c[s] / pop);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
  }
}

function drawPerf() {
  const p = prepCanvas($("#perfChart"));
  if (!p || sim.perf.length < 2) return;
  const { ctx, W, H, dpr } = p, max = Math.max(...sim.perf) * 1.15;
  ctx.fillStyle = "rgba(91,140,255,.15)"; ctx.strokeStyle = css("--accent"); ctx.lineWidth = 1.5 * dpr;
  ctx.beginPath();
  sim.perf.forEach((v, i) => {
    const x = (i / (sim.perf.length - 1)) * W, y = H - (v / max) * (H - 4 * dpr);
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
  ctx.lineTo(W, H); ctx.lineTo(0, H); ctx.closePath(); ctx.fill();
  ctx.fillStyle = css("--muted"); ctx.font = `${10 * dpr}px Segoe UI, sans-serif`;
  ctx.fillText("ms per simulated day", 4 * dpr, 12 * dpr);
}

/* ================================================================== BENCHMARK */
let BENCH_LAST = null, benchPoll = null;
function buildBenchEngines() {
  $("#bEngines").innerHTML = META.engines.map((e) => `
    <label class="${e.available ? "" : "off"}" title="${e.available ? e.description : e.reason}">
      <input type="checkbox" value="${e.key}" ${e.available ? "checked" : "disabled"}>
      <span class="swatch" style="background:${ENGINE_COLORS[e.key]}"></span>${e.label}
    </label>`).join("");
}
$("#btnBench").addEventListener("click", async () => {
  const workers = $("#bWorkers").value.split(/[ ,]+/).map(Number).filter((n) => n > 0);
  const engines = $$("#bEngines input:checked").map((i) => i.value);
  if (!engines.length || !workers.length) return toast("Pick at least one engine and one worker count.", true);
  if (sim.playing) { sim.playing = false; send({ type: "pause" }); setButtons(); }
  const r = await fetch("/api/benchmark", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ size: +$("#bSize").value, steps: +$("#bSteps").value, scaling: $("#bScaling").value, workers, engines }) });
  const j = await r.json();
  if (!r.ok) return toast(j.error || "Could not start benchmark", true);
  $("#btnBench").disabled = true; $("#btnBenchCancel").disabled = false;
  clearInterval(benchPoll);
  benchPoll = setInterval(pollBench, 700);
});
$("#btnBenchCancel").addEventListener("click", () => fetch("/api/benchmark/cancel", { method: "POST" }));

async function pollBench() {
  const s = await (await fetch("/api/benchmark")).json();
  const pct = s.total ? (100 * s.progress) / s.total : 0;
  $("#bBar").style.width = pct + "%";
  $("#bMsg").textContent = s.running ? `${s.progress}/${s.total} · ${s.message}` : s.error ? s.error : "Finished";
  if (!s.running) {
    clearInterval(benchPoll);
    $("#btnBench").disabled = false; $("#btnBenchCancel").disabled = true;
    if (s.error) toast(s.error, true);
    if (s.results && s.results.length) { BENCH_LAST = s; renderBench(s); }
  }
}

function renderBench(s) {
  const rs = s.results, scaling = s.config.scaling;
  const par = rs.filter((r) => r.engine !== "sequential");
  const best = par.reduce((a, r) => ((r.speedup || 0) > (a?.speedup || 0) ? r : a), null);
  $("#bBest").textContent = best ? best.speedup.toFixed(2) + "×" : "–";
  $("#bBestWho").textContent = best ? `${best.label}, ${best.workers} worker(s)` : "";
  $("#bTput").textContent = Math.max(...rs.map((r) => r.mcells_per_s)).toFixed(0);
  const allOk = rs.every((r) => r.correct);
  $("#bCorrect").innerHTML = allOk ? `<span class="ok">✓ ${rs.length}/${rs.length}</span>` : `<span class="bad">✗ ${rs.filter((r) => !r.correct).length} mismatched</span>`;
  $("#bCsv").textContent = s.csv ? `Saved to ${s.csv} (with a PNG chart next to it).` : "";

  const n = (v, d = 2) => (v == null ? "–" : v.toFixed(d));
  $("#bTable tbody").innerHTML = rs.map((r) => `<tr>
      <td><span class="swatch" style="background:${ENGINE_COLORS[r.engine]}"></span>${r.label}</td>
      <td class="num">${r.workers}</td><td class="num">${r.grid}</td><td class="num">${n(r.ms_per_step, 1)}</td>
      <td class="num">${n(r.mcells_per_s, 1)}</td><td class="num">${r.speedup != null ? n(r.speedup) + "×" : "–"}</td>
      <td class="num">${r.rel_speedup != null ? n(r.rel_speedup) + "×" : "–"}</td>
      <td class="num">${r.efficiency != null ? (r.efficiency * 100).toFixed(0) + "%" : "–"}</td>
      <td class="num">${n(r.serial_fraction, 3)}</td>
      <td class="${r.correct ? "ok" : "bad"}">${r.correct ? "✓ " : "✗ "}<span class="hint">${r.checksum}</span></td></tr>`).join("");

  const engines = [...new Set(par.map((r) => r.engine))];
  const series = (field) => engines.map((k) => ({
    name: rs.find((r) => r.engine === k).label, color: ENGINE_COLORS[k],
    points: rs.filter((r) => r.engine === k && r[field] != null).map((r) => [r.workers, r[field]]),
  })).filter((s) => s.points.length);

  const maxW = Math.max(...rs.map((r) => r.workers));
  if (scaling === "strong") {
    $("#bChart1Title").textContent = "Speedup vs sequential baseline";
    $("#bChart1").innerHTML = lineChart(series("speedup"), { xMax: maxW, xLabel: "workers (p)", yLabel: "speedup",
      ideal: true, ref: 1, refLabel: "sequential = 1×" });
  } else {
    $("#bChart1Title").textContent = "Time per day (weak scaling, ideally flat)";
    const seqS = { name: "Sequential", color: ENGINE_COLORS.sequential,
      points: rs.filter((r) => r.engine === "sequential").map((r) => [r.workers, r.ms_per_step]) };
    $("#bChart1").innerHTML = lineChart([seqS, ...series("ms_per_step")], { xMax: maxW, xLabel: "workers (p) · grid grows with p", yLabel: "ms / day" });
  }
  $("#bChart2").innerHTML = lineChart(series("efficiency"), { xMax: maxW, xLabel: "workers (p)", yLabel: "efficiency", yMaxMin: 1.1, ref: 1, refLabel: "ideal", pct: true });
}

function lineChart(series, o) {
  const W = 560, H = 340, L = 50, R = 16, T = 14, B = 84;
  const pw = W - L - R, ph = H - T - B;
  const all = series.flatMap((s) => s.points.map((p) => p[1]));
  let yMax = Math.max(...all, o.ideal ? o.xMax : 0, o.yMaxMin || 0, o.ref || 0) * 1.1 || 1;
  const xMin = 1, xMax = Math.max(o.xMax, 2);
  const X = (x) => L + ((x - xMin) / (xMax - xMin)) * pw, Y = (y) => T + ph * (1 - y / yMax);
  let g = "";
  const ticks = 5;
  for (let i = 0; i <= ticks; i++) {
    const v = (yMax * i) / ticks, y = Y(v);
    g += `<line class="gridl" x1="${L}" x2="${W - R}" y1="${y}" y2="${y}"/>`;
    g += `<text x="${L - 6}" y="${y + 4}" text-anchor="end">${o.pct ? (v * 100).toFixed(0) + "%" : v.toFixed(v < 10 ? 1 : 0)}</text>`;
  }
  const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p[0])).concat([1]))].sort((a, b) => a - b);
  for (const x of xs) g += `<text x="${X(x)}" y="${T + ph + 16}" text-anchor="middle">${x}</text>`;
  g += `<line class="axis" x1="${L}" x2="${W - R}" y1="${T + ph}" y2="${T + ph}"/><line class="axis" x1="${L}" x2="${L}" y1="${T}" y2="${T + ph}"/>`;
  g += `<text x="${L + pw / 2}" y="${T + ph + 34}" text-anchor="middle">${o.xLabel}</text>`;
  if (o.ideal) g += `<line x1="${X(1)}" y1="${Y(1)}" x2="${X(xMax)}" y2="${Y(xMax)}" stroke="#8b97b1" stroke-dasharray="5 5"/><text x="${X(xMax) - 4}" y="${Y(xMax) + 14}" text-anchor="end">ideal (linear)</text>`;
  if (o.ref) g += `<line x1="${L}" x2="${W - R}" y1="${Y(o.ref)}" y2="${Y(o.ref)}" stroke="#8b97b1" stroke-opacity=".5"/><text x="${W - R - 4}" y="${Y(o.ref) - 5}" text-anchor="end">${o.refLabel}</text>`;
  for (const s of series) {
    const pts = s.points.map((p) => `${X(p[0])},${Y(p[1])}`).join(" ");
    g += `<polyline points="${pts}" fill="none" stroke="${s.color}" stroke-width="2.5" stroke-linejoin="round"/>`;
    for (const p of s.points) g += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="4" fill="${s.color}"><title>${s.name} · p=${p[0]} · ${o.pct ? (p[1] * 100).toFixed(0) + "%" : p[1].toFixed(2)}</title></circle>`;
  }
  // legend
  let lx = L, ly = T + ph + 56;
  for (const s of series) {
    const label = s.name.length > 30 ? s.name.slice(0, 29) + "…" : s.name;
    const w = 22 + label.length * 6.2;
    if (lx + w > W - R) { lx = L; ly += 16; }
    g += `<rect x="${lx}" y="${ly - 9}" width="12" height="4" rx="2" fill="${s.color}"/><text x="${lx + 17}" y="${ly - 4}">${label}</text>`;
    lx += w;
  }
  return `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">${g}</svg>`;
}

/* ------------------------------------------------------------------ boot */
loadMeta().then(() => { setButtons(); connect(); }).catch((e) => toast("Could not reach the server: " + e, true));
fetch("/api/benchmark").then((r) => r.json()).then((s) => { if (s.results && s.results.length) BENCH_LAST = s; });
