/* PrecisionPilot demo page. All data comes from /api/story (one request) and /api/replay. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const SVG = "http://www.w3.org/2000/svg";

const S = {
  story: null, bs: null, budget: null, cfg: null,
  replay: null, idx: -1, timer: null, sample: null, measured: new Map(),
};

// ------------------------------------------------------------------ formatting
const fmt = {
  ms: (v) => (v == null ? "–" : v < 1 ? `${v.toFixed(2)} ms` : `${v.toFixed(2)} ms`),
  x: (v) => (v == null ? "–" : `${v.toFixed(2)}×`),
  mb: (v) => (v == null ? "–" : `${v.toFixed(v < 10 ? 1 : 0)} MB`),
  pp: (v) => (v == null ? "–" : `${v > 0.004 ? "+" : v < -0.004 ? "−" : "±"}${Math.abs(v).toFixed(2)} pp`),
  pct: (v) => `${Math.round(v)}%`,
  budget: (b) => `${b < 1 ? b.toFixed(1) : b.toFixed(b % 1 ? 1 : 0)} pp`,
};
const el = (tag, attrs = {}, html) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (html != null) e.innerHTML = html;
  return e;
};
const svgEl = (tag, attrs = {}) => {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
};
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

// ------------------------------------------------------------------ model of the data
const cfgStr = (a) => a.join("");
const toArr = (s) => [...s].map(Number);
const N = () => S.story.units.length;

function latency(cfg, bs) {
  const L = S.story.latency[String(bs)];
  const n = cfg.length;
  if (L.context) {
    const t = L.context;
    let v = 0;
    for (let u = 0; u < n; u++) v += cfg[u] ? t[n + u] : t[u];
    const seq = [0, ...cfg, 0];
    for (let k = 0; k <= n; k++) if (seq[k] !== seq[k + 1]) v += t[2 * n + k];
    return v;
  }
  return cfg.reduce((s, b, u) => s + (b ? L.int8[u] : L.fp16[u]), 0);
}
const accuracy = (cfg) => S.story.accuracy[parseInt(cfgStr(cfg), 2)];
const accChange = (cfg) => accuracy(cfg) - S.story.reference.fp32_val_subset;
const weightsMb = (cfg) => S.story.params.length
  ? cfg.reduce((s, b, u) => s + S.story.params[u] * (b ? 1 : 2), 0) / 1e6 : null;
const measured = (bs, cfg) => S.measured.get(`${bs}|${typeof cfg === "string" ? cfg : cfgStr(cfg)}`);
const pick = (bs, b) => S.story.picks.find((p) => p.batch_size === bs && Math.abs(p.budget_pp - b) < 1e-6);
const headline = (bs, b) => S.story.headline.filter((h) => h.batch_size === bs && Math.abs(h.budget_pp - b) < 1e-6);

function nearestMeasured(bs, cfg) {
  let best = null;
  for (const m of S.story.measured) {
    if (m.batch_size !== bs || m.gpu_footprint_mb == null) continue;
    let d = 0;
    for (let i = 0; i < cfg.length; i++) d += Number(m.config[i]) !== cfg[i];
    if (!best || d < best.d) best = { d, m };
  }
  return best;
}

// ------------------------------------------------------------------ tooltip
const tip = $("#tooltip");
function showTip(evt, html) {
  tip.innerHTML = html;
  tip.hidden = false;
  const pad = 12;
  const r = tip.getBoundingClientRect();
  let x = evt.clientX + pad;
  let y = evt.clientY + pad;
  if (x + r.width > innerWidth - 8) x = evt.clientX - r.width - pad;
  if (y + r.height > innerHeight - 8) y = evt.clientY - r.height - pad;
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}
const hideTip = () => { tip.hidden = true; };

// ------------------------------------------------------------------ shared controls
function buildControls() {
  for (const seg of $$('[data-bind="bs"]')) {
    seg.innerHTML = "";
    for (const bs of S.story.batch_sizes) {
      const b = el("button", { type: "button", role: "radio", "aria-checked": "false", "data-bs": bs }, String(bs));
      b.addEventListener("click", () => setBs(bs));
      seg.append(b);
    }
  }
  for (const sel of $$('[data-bind="budget"]')) {
    sel.innerHTML = "";
    for (const b of S.story.budgets) sel.append(el("option", { value: b }, `${fmt.budget(b)} max drop`));
    sel.addEventListener("change", () => setBudget(Number(sel.value)));
  }
}
function syncControls() {
  for (const b of $$('[data-bind="bs"] button')) b.setAttribute("aria-checked", String(Number(b.dataset.bs) === S.bs));
  for (const sel of $$('[data-bind="budget"]')) sel.value = String(S.budget);
}
function setBs(bs) { S.bs = bs; syncControls(); renderAll(); loadReplay(); }
function setBudget(b) { S.budget = b; syncControls(); renderAll(); loadReplay(); }

// ------------------------------------------------------------------ strips
function strip(container, cfg, { large = false, changed = [] } = {}) {
  container.innerHTML = "";
  S.story.units.forEach((name, u) => {
    const b = el(large ? "button" : "div", { class: "block", "data-p": cfg[u] });
    if (large) {
      b.type = "button";
      b.setAttribute("aria-pressed", String(cfg[u] === 1));
      b.setAttribute("aria-label", `${name}: ${cfg[u] ? "INT8" : "FP16"}. Click to switch.`);
      b.addEventListener("click", () => { S.cfg[u] = 1 - S.cfg[u]; renderPlayground(); });
    }
    if (changed.includes(u)) b.classList.add("is-changed");
    b.append(el("span", { class: "block__name" }, name), el("span", { class: "block__prec" }, cfg[u] ? "INT8" : "FP16"));
    container.append(b);
  });
}
function mini(cfg) {
  const s = el("span", { class: "strip--mini", role: "img", "aria-label": `layout ${cfg}` });
  for (const c of cfg) s.append(el("span", { "data-p": c }));
  return s;
}

// ------------------------------------------------------------------ hero
function renderHero() {
  const st = S.story;
  $("#hero-eyebrow").textContent = `ResNet-18 · CIFAR-10 · ${st.gpu_label} · TensorRT`;
  $("#footer-gpu").textContent = `results from ${st.gpu_label}`;
  const b = st.main_budget;
  const rows = st.batch_sizes.map((bs) => {
    const h = headline(bs, b);
    return { bs, fp16: h.find((r) => r.method === "all-FP16"), pp: h.find((r) => r.method === "PrecisionPilot") };
  }).filter((r) => r.pp && r.pp.speedup_vs_fp16 != null);
  const stats = $$("#hero-stats .stat");
  if (!rows.length) return;
  const best = rows.reduce((a, r) => (r.pp.speedup_vs_fp16 > a.pp.speedup_vs_fp16 ? r : a));
  stats[0].querySelector(".stat__value").textContent = fmt.x(best.pp.speedup_vs_fp16);
  stats[0].querySelector(".stat__note").textContent = `measured, ${best.bs} images per batch`;
  const big = rows[rows.length - 1];
  if (big.fp16?.gpu_footprint_mb && big.pp.gpu_footprint_mb) {
    stats[1].querySelector(".stat__value").textContent = fmt.pct(100 * (1 - big.pp.gpu_footprint_mb / big.fp16.gpu_footprint_mb));
    stats[1].querySelector(".stat__note").textContent = `${fmt.mb(big.pp.gpu_footprint_mb)} instead of ${fmt.mb(big.fp16.gpu_footprint_mb)}, ${big.bs} images per batch`;
  }
  const t = best.pp.test_drop_pp;
  stats[2].querySelector(".stat__value").textContent = t == null ? fmt.pp(-best.pp.val_drop_pp) : fmt.pp(-t);
  stats[2].querySelector(".stat__note").textContent = t == null ? "validation images" : "on 5,000 unseen test images, vs FP32";
}

// ------------------------------------------------------------------ 1 playground
function renderPlayground() {
  const bs = S.bs, cfg = S.cfg, fp16 = Array(N()).fill(0);
  strip($("#play-strip"), cfg, { large: true });
  const R = $("#play-readout");
  const set = (k, v) => { R.querySelector(`[data-m="${k}"]`).innerHTML = v; };

  const m = measured(bs, cfg), m16 = measured(bs, fp16);
  const lat = m ? m.measured_ms : latency(cfg, bs);
  const lat16 = m16 ? m16.measured_ms : latency(fp16, bs);
  set("lat", fmt.ms(lat));
  set("lat-note", `${fmt.x(lat16 / lat)} vs all-FP16 · ${m ? "measured on the GPU" : "predicted by the latency model"}`);

  const a = accChange(cfg);
  set("acc", `<span class="${a < -S.budget - 1e-9 ? "bad" : ""}">${fmt.pp(a)}</span>`);
  set("acc-note", a < -S.budget - 1e-9 ? `outside the ${fmt.budget(S.budget)} budget` : `within the ${fmt.budget(S.budget)} budget · 5,000 validation images`);

  const w = weightsMb(cfg), w16 = weightsMb(fp16);
  set("w", fmt.mb(w));
  set("w-note", w == null ? "" : `${fmt.pct(100 * (1 - w / w16))} smaller than FP16 (2 bytes → 1 byte per weight)`);

  if (m && m.gpu_footprint_mb != null) {
    set("mem", fmt.mb(m.gpu_footprint_mb));
    set("mem-note", m16?.gpu_footprint_mb ? `${fmt.pct(100 * (1 - m.gpu_footprint_mb / m16.gpu_footprint_mb))} less than FP16 · measured` : "measured");
  } else {
    const near = nearestMeasured(bs, cfg);
    set("mem", near ? `≈ ${fmt.mb(near.m.gpu_footprint_mb)}` : "–");
    set("mem-note", near ? `not measured; nearest measured layout differs in ${near.d} block${near.d === 1 ? "" : "s"}` : "not measured");
  }
}

// ------------------------------------------------------------------ 2 replay
async function loadReplay() {
  stopReplay();
  S.replay = null; S.idx = -1;
  $("#replay-final").hidden = true;
  $("#replay-status").textContent = "Press Play to watch the search.";
  strip($("#replay-strip"), Array(N()).fill(0));
  updateMeter(0);
  try {
    const q = new URLSearchParams({ gpu: S.story.gpu, batch_size: S.bs, budget: S.budget });
    const r = await fetch(`/api/replay?${q}`);
    if (!r.ok) throw new Error(await r.text());
    S.replay = r.json ? await r.json() : null;
  } catch (e) {
    $("#replay-status").textContent = "Could not load the search replay.";
  }
}
function updateMeter(n) {
  $("#replay-count").textContent = `${n} of 1,024`;
  $("#replay-fill").style.width = `${Math.max(0.4, (100 * n) / 1024)}%`;
}
const names = (us) => us.map((u) => S.story.units[u]).join(", ");
function diff(a, b) { const d = []; for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) d.push(i); return d; }

function replayStep() {
  const R = S.replay;
  if (!R) return false;
  if (S.idx >= R.steps.length - 1) { showFinal(); return false; }
  S.idx += 1;
  const st = R.steps[S.idx];
  const cfg = toArr(st.config);
  // the configuration the search currently holds (last accepted one)
  let held = Array(N()).fill(0);
  for (let i = 0; i < S.idx; i++) {
    const p = R.steps[i];
    if (p.phase === "search" && p.feasible) held = toArr(p.config);
  }
  const changed = st.phase === "scan" ? cfg.map((b, i) => (b ? i : -1)).filter((i) => i >= 0) : diff(held, cfg);
  strip($("#replay-strip"), cfg, { changed });
  const acc = `accuracy ${fmt.pp(-st.drop_pp)}`;
  const pred = `predicted ${fmt.ms(st.predicted_ms)}`;
  let msg;
  if (S.idx === 0) msg = `<strong>Start:</strong> everything in FP16, ${acc}.`;
  else if (st.phase === "scan") msg = `<strong>Scan:</strong> only <b>${names(changed)}</b> in INT8, ${acc}. The output change is recorded to rank the blocks.`;
  else if (st.phase === "search") msg = `<strong>Search:</strong> switch <b>${names(changed)}</b> to INT8, ${pred}, ${acc}: ${st.feasible ? "<span class='good'>kept</span>." : "<span class='bad'>over budget, undone</span>."}`;
  else msg = `<strong>Verify:</strong> another fast candidate from the model, ${pred}, ${acc}: ${st.feasible ? "added to the shortlist." : "<span class='bad'>over budget, skipped</span>."}`;
  $("#replay-status").innerHTML = msg;
  updateMeter(st.n_evals);
  if (S.idx === R.steps.length - 1) showFinal();
  return true;
}
function showFinal() {
  const R = S.replay;
  stopReplay();
  const fp16 = measured(S.bs, "0".repeat(N()));
  const tbody = $("#short-table tbody");
  tbody.innerHTML = "";
  for (const c of R.shortlist) {
    const tr = el("tr", c.config === R.final ? { class: "is-pilot" } : {});
    const td = el("td"); td.append(mini(c.config));
    tr.append(td,
      el("td", { class: "num" }, fmt.ms(c.predicted_ms)),
      el("td", { class: "num" }, c.measured_ms == null ? "<span class='muted'>not timed</span>" : fmt.ms(c.measured_ms)),
      el("td", { class: "num" }, fmt.pp(-c.drop_pp)),
      el("td", {}, c.config === R.final ? "<span class='tag'>fastest measured → chosen</span>"
        : c.config === R.pick ? "<span class='muted'>search's pick</span>" : ""));
    tbody.append(tr);
  }
  const fin = R.shortlist.find((c) => c.config === R.final);
  strip($("#replay-strip"), toArr(R.final));
  $("#replay-status").innerHTML = `<strong>Done.</strong> ${R.total_evals} accuracy checks instead of 1,024. Final layout: the fastest candidate <em>as measured on the GPU</em>.`;
  let note = "";
  if (fin?.measured_ms && fp16) note += `Final layout: ${fmt.ms(fin.measured_ms)} measured, ${fmt.x(fp16.measured_ms / fin.measured_ms)} faster than all-FP16 (${fmt.ms(fp16.measured_ms)}). `;
  if (R.pick !== R.final) note += "The search's own pick was not the fastest on the real GPU, which is exactly what the timing step is for. ";
  $("#replay-note").textContent = note;
  $("#replay-final").hidden = false;
  updateMeter(R.total_evals);
}
function stopReplay() {
  clearInterval(S.timer); S.timer = null;
  $("#replay-play").textContent = "Play";
}
function playReplay() {
  if (S.timer) { stopReplay(); return; }
  if (!S.replay) return;
  if (S.idx >= S.replay.steps.length - 1) { S.idx = -1; $("#replay-final").hidden = true; }
  $("#replay-play").textContent = "Pause";
  replayStep();
  S.timer = setInterval(() => { if (!replayStep()) stopReplay(); }, 750);
}

// ------------------------------------------------------------------ 3 batch layouts
function renderBatch() {
  const box = $("#batch-layouts");
  box.innerHTML = "";
  for (const bs of S.story.batch_sizes) {
    const p = pick(bs, S.budget);
    if (!p) continue;
    const h = headline(bs, S.budget).find((r) => r.method === "PrecisionPilot");
    const row = el("div", { class: "layout" });
    const n8 = p.config.split("").filter((c) => c === "1").length;
    row.append(el("div", { class: "layout__bs" }, `${bs} image${bs === 1 ? "" : "s"}<span>${n8} of ${N()} blocks in INT8</span>`));
    const s = el("div", { class: "strip" }); strip(s, toArr(p.config)); row.append(s);
    row.append(el("div", { class: "layout__res" },
      `<strong>${h?.speedup_vs_fp16 ? fmt.x(h.speedup_vs_fp16) : "–"}</strong><span>${fmt.ms(p.measured_ms)} per batch, measured</span>`));
    box.append(row);
  }
}

// ------------------------------------------------------------------ 4 memory charts
const SERIES = [
  { key: "all-FP16", label: "All FP16", color: "--c-fp16", dash: "" },
  { key: "all-INT8", label: "All INT8", color: "--c-int8", dash: "" },
  { key: "PrecisionPilot", label: "PrecisionPilot", color: "--c-pilot", dash: "6 4" },
];
function legend(box, items, box_ = false) {
  box.innerHTML = "";
  for (const it of items) {
    const s = el("span");
    const i = el("i", { class: box_ ? "box" : "" });
    i.style.background = css(it.color);
    s.append(i, document.createTextNode(it.label));
    box.append(s);
  }
}
function renderMemoryLines() {
  const plot = $("#mem-lines");
  plot.innerHTML = "";
  const bss = S.story.batch_sizes;
  const data = SERIES.map((s) => ({ ...s, pts: bss.map((bs) => {
    const r = headline(bs, S.budget).find((h) => h.method === s.key);
    return r && r.gpu_footprint_mb != null ? { bs, v: r.gpu_footprint_mb, r } : null;
  }).filter(Boolean) })).filter((s) => s.pts.length);
  if (!data.length) { plot.innerHTML = "<p class='muted'>No memory measurements in these results.</p>"; return; }
  legend($("#mem-legend"), data);
  const W = 480, H = 260, m = { l: 44, r: 64, t: 12, b: 32 };
  const max = Math.max(...data.flatMap((s) => s.pts.map((p) => p.v))) * 1.1;
  const x = (i) => m.l + (i * (W - m.l - m.r)) / Math.max(1, bss.length - 1);
  const y = (v) => H - m.b - (v / max) * (H - m.t - m.b);
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "GPU memory by batch size" });
  const step = max > 200 ? 50 : max > 80 ? 20 : 10;
  for (let v = 0; v <= max; v += step) {
    svg.append(svgEl("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), class: "grid" }));
    const t = svgEl("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }); t.textContent = v; svg.append(t);
  }
  bss.forEach((bs, i) => {
    const t = svgEl("text", { x: x(i), y: H - m.b + 18, "text-anchor": "middle" });
    t.textContent = `${bs} image${bs === 1 ? "" : "s"}`; svg.append(t);
  });
  const yl = svgEl("text", { x: 0, y: m.t, "text-anchor": "start" }); yl.textContent = "MB"; svg.append(yl);
  const labelled = new Set();
  for (const s of data) {
    const color = css(s.color);
    const d = s.pts.map((p, k) => `${k ? "L" : "M"}${x(bss.indexOf(p.bs))},${y(p.v)}`).join("");
    svg.append(svgEl("path", { d, fill: "none", stroke: color, "stroke-width": s.key === "all-INT8" ? 6 : 2, "stroke-opacity": s.key === "all-INT8" ? 0.35 : 1, "stroke-dasharray": s.dash, "stroke-linecap": "round" }));
    for (const p of s.pts) {
      const cx = x(bss.indexOf(p.bs)), cy = y(p.v);
      svg.append(svgEl("circle", { cx, cy, r: 4.5, fill: color, stroke: css("--surface"), "stroke-width": 2 }));
      const hit = svgEl("circle", { cx, cy, r: 14, class: "hit" });
      hit.addEventListener("mousemove", (e) => showTip(e, `<b>${s.label}</b>, ${p.bs} image${p.bs === 1 ? "" : "s"}<br>${fmt.mb(p.v)} GPU memory<br>weights ${fmt.mb(p.r.engine_mb)} · activations ${fmt.mb(p.r.activation_memory_mb)}`));
      hit.addEventListener("mouseleave", hideTip);
      svg.append(hit);
    }
    const last = s.pts[s.pts.length - 1];
    const key = Math.round(last.v);
    if (!labelled.has(key)) {
      labelled.add(key);
      const t = svgEl("text", { x: x(bss.indexOf(last.bs)) + 10, y: y(last.v) + 4, class: "lbl" });
      t.textContent = fmt.mb(last.v); svg.append(t);
    }
  }
  plot.append(svg);
}
function renderMemoryParts() {
  const plot = $("#mem-parts");
  plot.innerHTML = "";
  const rows = SERIES.map((s) => ({ s, r: headline(S.bs, S.budget).find((h) => h.method === s.key) }))
    .filter((d) => d.r && d.r.engine_mb != null);
  const parts = [
    { key: "w", label: "Weights", color: "--part-1" },
    { key: "a", label: "Activations", color: "--part-2" },
    { key: "o", label: "Buffers + runtime", color: "--part-3" },
  ];
  legend($("#mem-parts-legend"), parts, true);
  if (!rows.length) { plot.innerHTML = "<p class='muted'>No memory measurements in these results.</p>"; return; }
  const vals = rows.map(({ s, r }) => {
    const w = r.engine_mb, a = r.activation_memory_mb ?? 0;
    const tot = r.gpu_footprint_mb ?? w + a;
    return { s, r, parts: [w, a, Math.max(0, tot - w - a)], tot };
  });
  const W = 420, rowH = 44, m = { l: 104, r: 64, t: 4, b: 8 };
  const H = m.t + m.b + rowH * vals.length;
  const max = Math.max(...vals.map((v) => v.tot)) * 1.05;
  const x = (v) => m.l + (v / max) * (W - m.l - m.r);
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "GPU memory breakdown" });
  vals.forEach((v, i) => {
    const y0 = m.t + i * rowH + 8, h = rowH - 16;
    const name = svgEl("text", { x: m.l - 10, y: y0 + h / 2 + 4, "text-anchor": "end" });
    name.textContent = v.s.label; svg.append(name);
    let acc = 0;
    v.parts.forEach((p, k) => {
      if (p <= 0) return;
      const rect = svgEl("rect", { x: x(acc), y: y0, width: Math.max(0, x(acc + p) - x(acc) - 2), height: h, rx: 3, fill: css(parts[k].color) });
      rect.addEventListener("mousemove", (e) => showTip(e, `<b>${v.s.label}</b>: ${parts[k].label.toLowerCase()}<br>${fmt.mb(p)} of ${fmt.mb(v.tot)}`));
      rect.addEventListener("mouseleave", hideTip);
      svg.append(rect);
      acc += p;
    });
    const t = svgEl("text", { x: x(acc) + 6, y: y0 + h / 2 + 4, class: "lbl" });
    t.textContent = fmt.mb(v.tot); svg.append(t);
  });
  plot.append(svg);
}
function renderMemoryText() {
  const host = S.story.measured.map((m) => m.host_ram_mb).filter((v) => v != null);
  $("#memory-host").textContent = host.length
    ? `Host RAM (the computer's main memory) grows by ${Math.min(...host).toFixed(0)} to ${Math.max(...host).toFixed(0)} MB when an engine is loaded, about the same for every layout: precision changes GPU memory, not RAM.`
    : "";
  const fp = headline(S.story.batch_sizes.at(-1), S.budget);
  const a = fp.find((r) => r.method === "all-FP16"), p = fp.find((r) => r.method === "PrecisionPilot");
  if (a?.gpu_footprint_mb && p?.gpu_footprint_mb) {
    $("#memory-lede").textContent = `How much GPU memory the model occupies while it runs: weights, the intermediate results between layers (activations) and TensorRT's buffers. INT8 stores each number in one byte instead of two, so the saving grows with the batch: ${fmt.pct(100 * (1 - p.gpu_footprint_mb / a.gpu_footprint_mb))} less with ${S.story.batch_sizes.at(-1)} images per batch.`;
  }
}

// ------------------------------------------------------------------ 5 results
const METHOD_NOTE = {
  "all-FP16": "everything 16-bit", "all-INT8": "everything 8-bit",
  "Original method": "rank once, sum per-block timings", PrecisionPilot: "this project",
};
function renderResults() {
  const tbody = $("#results-table tbody");
  tbody.innerHTML = "";
  for (const r of headline(S.bs, S.budget)) {
    const tr = el("tr", r.method === "PrecisionPilot" ? { class: "is-pilot" } : {});
    const td = el("td"); td.append(mini(r.config));
    const acc = r.test_drop_pp == null ? null : -r.test_drop_pp;
    const over = !r.feasible ? " <span class='tag tag--warn'>over budget</span>" : "";
    tr.append(
      el("td", {}, `${r.method}<br><span class="muted">${METHOD_NOTE[r.method] || ""}</span>`),
      td,
      el("td", { class: "num" }, fmt.ms(r.measured_ms)),
      el("td", { class: "num" }, fmt.x(r.speedup_vs_fp16)),
      el("td", { class: "num" }, fmt.pp(acc) + over),
      el("td", { class: "num" }, fmt.mb(r.gpu_footprint_mb)),
      el("td", { class: "num" }, r.method.startsWith("all-") ? "–" : String(r.n_evals)),
    );
    tbody.append(tr);
  }
}

// ------------------------------------------------------------------ 6 try it
async function loadSamples() {
  try {
    const r = await fetch("/api/samples?n=12");
    if (!r.ok) throw new Error();
    const box = $("#samples");
    for (const s of await r.json()) {
      const b = el("button", { type: "button", role: "option", "aria-selected": "false", "aria-label": s.label });
      b.append(el("img", { src: s.png, alt: s.label }));
      b.addEventListener("click", () => {
        $$("#samples button").forEach((x) => x.setAttribute("aria-selected", "false"));
        b.setAttribute("aria-selected", "true");
        S.sample = s;
        predict();
      });
      box.append(b);
    }
  } catch { $("#samples").innerHTML = "<p class='muted'>Sample images are unavailable (no dataset on this machine).</p>"; }
}
function bars(list, ref) {
  const d = el("div", { class: "bars" + (ref ? " bar--ref" : "") });
  for (const p of list) {
    const b = el("div", { class: "bar" + (ref ? " bar--ref" : "") },
      `<span>${p.label}</span><span class="mono">${(100 * p.prob).toFixed(1)}%</span><div class="bar__track"><div class="bar__fill" style="width:${100 * p.prob}%"></div></div>`);
    d.append(b);
  }
  return d;
}
function showPrediction(out, img, truth) {
  const box = $("#predict");
  box.innerHTML = "";
  const head = el("div", { class: "predict__head" });
  head.append(el("img", { src: img, alt: "" }),
    el("div", {}, `${truth ? `True class: <b>${truth}</b><br>` : ""}${out.agree ? "<span class='good'>Both give the same answer.</span>" : "<span class='bad'>The answers differ.</span>"}`));
  const cols = el("div", { class: "predict__cols" });
  const a = el("div"); a.append(el("h3", { class: "sub" }, "FP32 (reference)"), bars(out.fp32, true));
  const b = el("div"); b.append(el("h3", { class: "sub" }, "Your layout"), mini(out.config), bars(out.mixed, false));
  cols.append(a, b);
  box.append(head, cols);
}
async function predict() {
  if (!S.sample) return;
  const q = new URLSearchParams({ sample_id: S.sample.id, config: cfgStr(S.cfg) });
  try {
    const r = await fetch(`/api/predict?${q}`);
    if (!r.ok) throw new Error();
    showPrediction(await r.json(), S.sample.png, S.sample.label);
  } catch { $("#predict").innerHTML = "<p class='muted'>Prediction unavailable (model checkpoint not found).</p>"; }
}
$("#upload").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  try {
    const r = await fetch(`/api/upload?config=${cfgStr(S.cfg)}`, { method: "POST", body: fd });
    if (!r.ok) throw new Error();
    const out = await r.json();
    showPrediction(out, out.png, null);
  } catch { $("#predict").innerHTML = "<p class='muted'>Could not run that image.</p>"; }
});

// ------------------------------------------------------------------ details
function renderDetails() {
  const st = S.story, ref = st.reference;
  const items = [];
  if (ref.n_val_subset) items.push(`Accuracy of all 1,024 layouts measured on ${ref.n_val_subset.toLocaleString()} validation images (one image = ${(100 / ref.n_val_subset).toFixed(2)} pp). Test accuracy on ${ref.n_test?.toLocaleString() ?? "5,000"} separate images, used only for the final report.`);
  if (ref.fp32_test != null) items.push(`FP32 reference: ${ref.fp32_val_subset.toFixed(2)}% validation, ${ref.fp32_test.toFixed(2)}% test.`);
  if (st.stability) items.push(`Ranking blocks by output change (KL divergence) is far more reproducible than by top-1 accuracy: bootstrap rank correlation ${st.stability.rank_stability_kl.toFixed(2)} vs ${st.stability.rank_stability_accuracy_drop.toFixed(2)}.`);
  if (st.recipes) {
    const r = Object.fromEntries(st.recipes.map((x) => [x.recipe, x.drop_vs_fp32]));
    if (r.careful != null && r.naive != null) items.push(`All-INT8 accuracy drop: ${r.careful.toFixed(2)} pp with careful calibration (per-channel weight scales), ${r.naive.toFixed(2)} pp with the simplest recipe (one scale per layer, min/max ranges). ResNet-18 tolerates INT8 well either way.`);
  }
  items.push(`Latency: TensorRT engines on the ${st.gpu_label}, median of 100 runs after warm-up. Every layout shown as “measured” was built and timed as a full engine; others are predicted by the latency model, fitted to about 60 measured layouts per batch size.`);
  items.push("Memory: weights = engine size; activations = TensorRT's scratch memory; total = drop in free GPU memory after loading the engine, creating its context and running one batch.");
  $("#details-body").innerHTML = `<ul>${items.map((i) => `<li>${i}</li>`).join("")}</ul>`;
}

// ------------------------------------------------------------------ wiring
function renderAll() {
  renderPlayground();
  renderBatch();
  renderMemoryLines();
  renderMemoryParts();
  renderMemoryText();
  renderResults();
}
$$("[data-preset]").forEach((b) => b.addEventListener("click", () => {
  const p = b.dataset.preset;
  if (p === "fp16") S.cfg = Array(N()).fill(0);
  else if (p === "int8") S.cfg = Array(N()).fill(1);
  else { const k = pick(S.bs, S.budget); if (k) S.cfg = toArr(k.config); }
  renderPlayground();
  if (S.sample) predict();
}));
$("#play-strip").addEventListener("click", () => { if (S.sample) predict(); });
$("#replay-play").addEventListener("click", playReplay);
$("#replay-step").addEventListener("click", () => { stopReplay(); replayStep(); });
$("#replay-reset").addEventListener("click", loadReplay);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (S.story) renderAll(); });

async function init() {
  const r = await fetch("/api/story");
  const st = await r.json();
  if (!st.ready) { $("#not-ready").hidden = false; return; }
  S.story = st;
  for (const m of st.measured) S.measured.set(`${m.batch_size}|${m.config}`, m);
  S.bs = st.batch_sizes.includes(8) ? 8 : st.batch_sizes[0];
  S.budget = st.budgets.includes(st.main_budget) ? st.main_budget : st.budgets.at(-1);
  const p = pick(S.bs, S.budget);
  S.cfg = p ? toArr(p.config) : Array(st.units.length).fill(0);
  buildControls();
  syncControls();
  renderHero();
  renderAll();
  renderDetails();
  loadReplay();
  loadSamples();
}
init();
