/* UI controller. All computations happen in web/worker.js (Pyodide). */
"use strict";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const C = { blue: "#2a78d6", orange: "#eb6834", aqua: "#1baf7a", grey: "#8a8985", navy: "#0f2340", ink2: "#4a5568", grid: "#e9ecf0" };
const PLOT_CFG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d"] };
const baseLayout = (extra = {}) => Object.assign({
  margin: { l: 56, r: 16, t: 10, b: 44 },
  paper_bgcolor: "#fff", plot_bgcolor: "#fff",
  font: { family: "Inter, sans-serif", size: 12, color: "#0f1a2a" },
  xaxis: { gridcolor: C.grid, zeroline: false, linecolor: "#c6cdd8" },
  yaxis: { gridcolor: C.grid, zeroline: false, linecolor: "#c6cdd8" },
  hoverlabel: { font: { family: "JetBrains Mono, monospace", size: 12 } },
  showlegend: false,
}, extra);

/* ----------------------------------------------------------------- tabs */
$$(".tab").forEach((b) => b.addEventListener("click", () => {
  $$(".tab").forEach((t) => { t.classList.toggle("active", t === b); t.setAttribute("aria-selected", t === b); });
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + b.dataset.tab));
  try { localStorage.setItem("tab", b.dataset.tab); } catch (e) { /* storage unavailable */ }
  window.dispatchEvent(new Event("resize"));
}));
try { const t = localStorage.getItem("tab"); if (t) $(`.tab[data-tab="${t}"]`)?.click(); } catch (e) { /* ignore */ }

/* ---------------------------------------------------------- worker mgmt */
let worker = null, ready = false, runtimeInfo = null, seq = 0;
const pending = new Map();

function setRuntime(state, text) {
  const dot = $("#runtime .dot");
  dot.className = "dot " + state;
  $("#runtime-text").textContent = text;
}

function startWorker() {
  ready = false;
  setRuntime("loading", "Loading Python runtime…");
  worker = new Worker("web/worker.js");
  worker.onmessage = (ev) => {
    const m = ev.data;
    if (m.type === "status") setRuntime("loading", m.text);
    else if (m.type === "ready") {
      ready = true; runtimeInfo = m;
      setRuntime("ok", `Engines v${m.version} · Pyodide ${m.pyodide}`);
      $("#about-versions").textContent = `Runtime in this page: engines v${m.version}, Pyodide ${m.pyodide}, NumPy / SciPy ${m.libs}.`;
    } else if (m.type === "fatal") {
      setRuntime("bad", "Runtime failed to load");
      for (const [, p] of pending) p.reject({ text: "The Python runtime could not be loaded: " + m.text });
      pending.clear();
    } else if (m.type === "result" || m.type === "error") {
      const p = pending.get(m.id);
      if (!p) return;
      pending.delete(m.id);
      m.type === "result" ? p.resolve(m) : p.reject(m);
    }
  };
  worker.onerror = (e) => {
    setRuntime("bad", "Worker error");
    for (const [, p] of pending) p.reject({ text: String(e.message || e), oom: /memory/i.test(String(e.message)) });
    pending.clear();
  };
}
startWorker();

function run(engine, params) {
  const id = ++seq;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, engine, params });
  });
}

function cancelAll(reason) {
  worker.terminate();
  for (const [, p] of pending) p.reject({ text: reason, cancelled: true });
  pending.clear();
  startWorker();
}

/* --------------------------------------------------------------- helpers */
const fmt = (x, d = 7) => (x == null || !isFinite(x) ? "—" : Number(x).toPrecision(d));
const fexp = (x, d = 2) => (x == null || !isFinite(x) ? "—" : Number(x).toExponential(d));
const fsec = (s) => (s == null ? "—" : s < 1 ? (s * 1000).toFixed(0) + " ms" : s.toFixed(2) + " s");
function parseNum(v) { if (typeof v === "string") v = v.trim().replace(",", "."); if (v === "" || v == null) return NaN; return Number(v); }
function download(name, text, mime) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: mime }));
  a.download = name; document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
}
function csvEscape(v) { const s = v == null ? "" : String(v); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; }
function rowsToCsv(rows) {
  if (!rows.length) return "";
  const keys = Object.keys(rows[0]);
  return [keys.join(","), ...rows.map((r) => keys.map((k) => csvEscape(r[k])).join(","))].join("\n") + "\n";
}
function setStatus(el, kind, html) {
  el.className = "card status-card" + (kind ? " " + kind : "");
  el.innerHTML = (kind === "running" ? '<span class="spinner"></span>' : "") + `<span>${html}</span>`;
}
function badge(kind, text) { return `<span class="badge ${kind}">${text}</span>`; }
function timer(el, label) {
  const t0 = performance.now();
  const tick = () => setStatus(el, "running", `${label} — ${((performance.now() - t0) / 1000).toFixed(1)} s${ready ? "" : " (waiting for the Python runtime to load)"}`);
  tick();
  const h = setInterval(tick, 200);
  return () => clearInterval(h);
}
function errText(e) {
  if (e.cancelled) return "Computation cancelled. The runtime is restarting.";
  if (e.oom) return "Resource limit: the browser ran out of memory. Reduce Lmax / the horizon cap, or run the engine locally (see README).";
  return "Computation failed: " + (e.text || e);
}
function provenance() {
  return { exported_at: new Date().toISOString(), page: location.href, runtime: runtimeInfo ? { engines: runtimeInfo.version, pyodide: runtimeInfo.pyodide, numpy_scipy: runtimeInfo.libs } : null };
}

/* ======================================================== ENGINE 1 (DS) */
let dsLast = null;
function readDs() {
  const f = $("#ds-form"), errs = [];
  $$("input", f).forEach((i) => i.classList.remove("invalid"));
  const bad = (n, m) => { errs.push(m); f.elements[n].classList.add("invalid"); };
  const q = parseNum(f.q.value), z = parseNum(f.z.value), delta = parseNum(f.delta.value);
  const Bs = f.B.value.trim(), B = Bs === "" ? null : parseNum(Bs);
  const tl = parseNum(f.time_limit.value), nmax = parseNum(f.n_max.value);
  if (!(q > 0 && q < 0.5)) bad("q", "q must satisfy 0 < q < 1/2.");
  if (!(Number.isInteger(z) && z >= 1)) bad("z", "z must be an integer ≥ 1.");
  else if (z > 200) bad("z", "z > 200 is outside the supported domain of the web version.");
  if (!(delta > 0)) bad("delta", "δ must be a number > 0 (e.g. 1e-6).");
  else if (delta < 1e-14) bad("delta", "δ < 1e-14 is below what double precision can justify (rounding ~1e-16 per step).");
  if (B !== null && !(B > 0)) bad("B", "B must be > 0 (BTC per block), or left empty.");
  if (!(tl > 0)) bad("time_limit", "Time budget must be > 0 s.");
  if (!(Number.isInteger(nmax) && nmax >= 4 * z + 20)) bad("n_max", "Horizon cap must be an integer ≥ 4z + 20.");
  $("#ds-err").textContent = errs.join("\n");
  return errs.length ? null : { q, z, delta, B, time_limit: tl, n_max: nmax };
}

$$("[data-ds]").forEach((b) => b.addEventListener("click", () => {
  const [q, z] = b.dataset.ds.split(","); const f = $("#ds-form");
  f.q.value = q; f.z.value = z; f.delta.value = "1e-6";
}));

let dsBusy = false;
$("#ds-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (dsBusy) return;
  const p = readDs(); if (!p) return;
  dsBusy = true; $("#ds-run").disabled = true; $("#ds-cancel").hidden = false;
  const stop = timer($("#ds-status"), `Running Algorithm 1 for q = ${p.q}, z = ${p.z}, δ = ${p.delta}`);
  try {
    const m = await run("ds", p);
    stop();
    if (m.result.error) { setStatus($("#ds-status"), "error", "Invalid input: " + m.result.error); return; }
    dsLast = { params: p, result: m.result, provenance: provenance() };
    renderDs(m.result);
    setStatus($("#ds-status"), "", `Done in ${fsec(m.result.elapsed_s)} (engine time). Status: <b>${m.result.status}</b>.`);
  } catch (e) { stop(); setStatus($("#ds-status"), "error", errText(e)); }
  finally { dsBusy = false; $("#ds-run").disabled = false; $("#ds-cancel").hidden = true; }
});
$("#ds-cancel").addEventListener("click", () => cancelAll("cancelled"));

function digitsFor(beta) {
  // number of significant digits justified by the truncation bound (and capped by float64 rounding)
  if (!(beta > 0)) return 12;
  return Math.max(2, Math.min(12, Math.floor(-Math.log10(beta))));
}

function renderDs(r) {
  $("#ds-result").hidden = false; $("#ds-charts").hidden = false;
  const d = digitsFor(r.beta);
  $("#ds-v").textContent = fmt(r.v_n, Math.max(d, 7));
  $("#ds-bracket").textContent = `[${fmt(r.v_lower, d + 1)}, ${fmt(r.v_n, d + 1)}]`;
  if (r.B != null) { $("#ds-btc").textContent = `${fmt(r.v_btc, Math.min(d, 9))} BTC`; $("#ds-btc-u").textContent = `B × v_n with B = ${r.B} BTC/block (user input)`; }
  else { $("#ds-btc").textContent = "—"; $("#ds-btc-u").textContent = "no block reward B given"; }
  const complete = r.status === "complete";
  $("#ds-badges").innerHTML = [
    complete ? badge("ok", "complete: β ≤ δ") : badge("warn", "INCOMPLETE: " + r.message),
    badge("info", `${d} significant digits certified by β (exact arithmetic)`),
    r.steps.every((s) => s.inner_converged) ? badge("ok", "inner loop converged at every horizon") : badge("bad", "inner loop did not converge"),
  ].join("");
  const last = r.steps[r.steps.length - 1];
  const rows = [
    ["Parameters", `q = ${r.q}, p = ${fmt(1 - r.q, 6)}, z = ${r.z}, δ = ${r.delta}`],
    ["Computed value v_n = 1/θ", `${r.v_n} block rewards`],
    ["η_n = θ (cost per abandoned block)", r.eta_n],
    ["Truncation bound β", `${fexp(r.beta, 3)}  (target δ = ${r.delta})`],
    ["Final horizon n (bounds a + h)", `${r.n_final}  (start 4z+20 = ${r.settings.n0}, doubled ${r.steps.length - 1}×)`],
    ["Backward inductions (total)", `${r.inductions_total}  (per horizon: ${r.steps.map((s) => s.inner_iterations).join(", ")})`],
    ["Success probability P of σ_n", fmt(r.P, 10)],
    ["Expected abandoned blocks L of σ_n", fmt(r.L, 10)],
    ["Last inner step: (θ − θ′)/θ", fexp(last.inner_gap, 2) + "  (stop rule θ ≤ (1+1e-15)θ′)"],
    ["Residual F_n(θ′) at the last induction", fexp(last.F_residual, 2)],
    ["Computation time", `${fsec(r.elapsed_s)} (in-browser, Pyodide)`],
    ["Engine", `${r.method}, v${r.engine_version}, ${r.settings.float}`],
  ];
  $("#ds-diag").innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
  $("#ds-note").innerHTML = `Interpretation: a single double spend of a payment worth more than v* = ${fmt(r.v_n, 6)} block rewards can beat honest mining in expectation; below it, no strategy can. ` +
    `Only the truncation error is bounded by β; rounding errors are not certified (measured ≈ 1e-16 relative on the reference cases, see report).`;

  const ns = r.steps.map((s) => s.n);
  Plotly.react("ds-plot-steps", [
    { x: ns, y: r.steps.map((s) => s.v_n), mode: "lines+markers", line: { color: C.blue, width: 2 }, marker: { size: 8 }, name: "v_n", xaxis: "x", yaxis: "y",
      hovertemplate: "n = %{x}<br>v_n = %{y:.10g}<extra></extra>" },
    { x: ns, y: r.steps.map((s) => s.beta), mode: "lines+markers", line: { color: C.orange, width: 2 }, marker: { size: 8 }, name: "β", xaxis: "x2", yaxis: "y2",
      hovertemplate: "n = %{x}<br>β = %{y:.3e}<extra></extra>" },
    { x: [ns[0], ns[ns.length - 1]], y: [r.delta, r.delta], mode: "lines", line: { color: C.grey, dash: "dash", width: 1.5 }, xaxis: "x2", yaxis: "y2", hoverinfo: "skip", name: "δ" },
  ], baseLayout({
    grid: { rows: 1, columns: 2, pattern: "independent" },
    xaxis: { type: "log", title: "horizon n", gridcolor: C.grid, tickvals: ns },
    yaxis: { title: { text: "v_n (block rewards)", standoff: 8 }, gridcolor: C.grid, tickformat: ".7g", automargin: true },
    xaxis2: { type: "log", title: "horizon n", gridcolor: C.grid, tickvals: ns },
    yaxis2: { type: "log", title: "β (dashed: δ)", gridcolor: C.grid, exponentformat: "e" },
    margin: { l: 90, r: 12, t: 10, b: 44 },
  }), PLOT_CFG);

  const G = r.strategy_grid, m = G.length;
  const zz = [], txt = [];
  for (let h = 0; h < m; h++) {
    zz.push([]); txt.push([]);
    for (let a = 0; a < m; a++) {
      const v = G[a][h]; zz[h].push(v < 0 ? null : v);
      txt[h].push(v < 0 ? "" : ["Abandon", "Toss", "Crush"][v]);
    }
  }
  Plotly.react("ds-plot-strategy", [{
    type: "heatmap", z: zz, text: txt, zmin: -0.5, zmax: 2.5, xgap: 1, ygap: 1, showscale: false,
    colorscale: [[0, C.orange], [0.333, C.orange], [0.334, "#e9e8e4"], [0.666, "#e9e8e4"], [0.667, C.blue], [1, C.blue]],
    hovertemplate: "a = %{x}, h = %{y}<br>%{text}<extra></extra>",
  }], baseLayout({
    xaxis: { title: "a (attacker blocks)", gridcolor: "rgba(0,0,0,0)", constrain: "domain" },
    yaxis: { title: "h (honest blocks)", gridcolor: "rgba(0,0,0,0)", scaleanchor: "x" },
    annotations: [{ x: 1, y: 1.02, xref: "paper", yref: "paper", showarrow: false, xanchor: "right", text: "<span style='color:#eb6834'>■</span> Abandon  <span style='color:#bdbcb7'>■</span> Toss  <span style='color:#2a78d6'>■</span> Crush", font: { size: 12 } }],
    margin: { l: 56, r: 16, t: 26, b: 44 },
  }), PLOT_CFG);
}

$("#ds-json").addEventListener("click", () => {
  if (!dsLast) return;
  const out = { ...dsLast, result: { ...dsLast.result } };
  download(`double_spend_q${dsLast.params.q}_z${dsLast.params.z}.json`, JSON.stringify(out, null, 1), "application/json");
});
$("#ds-csv").addEventListener("click", () => {
  if (!dsLast) return;
  const r = dsLast.result;
  const summary = { q: r.q, z: r.z, delta: r.delta, B: r.B, status: r.status, v_n: r.v_n, v_lower: r.v_lower, eta_n: r.eta_n, beta: r.beta, n_final: r.n_final,
    inductions_total: r.inductions_total, P: r.P, L: r.L, v_btc: r.v_btc, elapsed_s: r.elapsed_s, engine_version: r.engine_version, runtime: "pyodide", exported_at: dsLast.provenance.exported_at };
  const csv = "# summary\n" + rowsToCsv([summary]) + "# horizons\n" + rowsToCsv(r.steps);
  download(`double_spend_q${r.q}_z${r.z}.csv`, csv, "text/csv");
});

let curveBusy = false;
$("#ds-curve").addEventListener("click", async () => {
  if (curveBusy || dsBusy) return;
  const p = readDs(); if (!p) return;
  curveBusy = true; $("#ds-curve").disabled = true;
  const qs = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45];
  const xs = [], ys = [], st = [];
  $("#ds-plot-curve").hidden = false;
  const draw = () => Plotly.react("ds-plot-curve", [{ x: [...xs], y: [...ys], text: [...st], mode: "lines+markers", line: { color: C.blue, width: 2 }, marker: { size: 8 },
    hovertemplate: "q = %{x}<br>v* ≈ %{y:.7g}<br>%{text}<extra></extra>" }],
  baseLayout({ xaxis: { title: "q", gridcolor: C.grid, range: [0.03, 0.47] }, yaxis: { title: `v* (block rewards), z = ${p.z}`, type: "log", gridcolor: C.grid } }), PLOT_CFG);
  try {
    for (const q of qs) {
      $("#ds-curve").textContent = `Computing q = ${q}…`;
      const m = await run("ds", { ...p, q, time_limit: Math.min(p.time_limit, 30) });
      if (m.result.error) { $("#ds-err").textContent = `q = ${q}: ${m.result.error}`; break; }
      xs.push(q); ys.push(m.result.v_n); st.push(m.result.status === "complete" ? `β = ${fexp(m.result.beta)}` : "INCOMPLETE"); draw();
    }
  } catch (e) { $("#ds-err").textContent = errText(e); }
  finally { curveBusy = false; $("#ds-curve").disabled = false; $("#ds-curve").textContent = "Plot v*(q) for this z"; }
});

/* ======================================================== ENGINE 2 (SM) */
let smLast = null;
function readSm() {
  const f = $("#sm-form"), errs = [];
  $$("input", f).forEach((i) => i.classList.remove("invalid"));
  const bad = (n, m) => { errs.push(m); f.elements[n].classList.add("invalid"); };
  const alpha = parseNum(f.alpha.value), gamma = parseNum(f.gamma.value), Lmax = parseNum(f.Lmax.value);
  const eps = parseNum(f.eps.value), eps_up = parseNum(f.eps_up.value), tl = parseNum(f.time_limit.value);
  if (!(alpha > 0 && alpha < 0.5)) bad("alpha", "α must satisfy 0 < α < 1/2.");
  if (!(gamma >= 0 && gamma <= 1)) bad("gamma", "γ must satisfy 0 ≤ γ ≤ 1.");
  if (!(Number.isInteger(Lmax) && Lmax >= 3)) bad("Lmax", "Lmax must be an integer ≥ 3.");
  else if (Lmax > 80) bad("Lmax", "Lmax > 80 exceeds the browser budget (≈ 20 000 states). Run larger cases locally: python -m engines.selfish_mining.");
  if (!(eps > 0 && eps < 8 * alpha)) bad("eps", "ε must satisfy 0 < ε < 8α.");
  else if (eps < 1e-8) bad("eps", "ε < 1e-8 is not supported (value-iteration rounding).");
  if (!(eps_up > 0 && eps_up < 1)) bad("eps_up", "ε′ must satisfy 0 < ε′ < 1.");
  if (!(tl > 0)) bad("time_limit", "Time budget must be > 0 s.");
  $("#sm-err").textContent = errs.join("\n");
  return errs.length ? null : { alpha, gamma, Lmax, eps, eps_up, variant: f.variant.value, time_limit: tl };
}
$$("[data-sm]").forEach((b) => b.addEventListener("click", () => {
  const [a, g, L] = b.dataset.sm.split(","); const f = $("#sm-form");
  f.alpha.value = a; f.gamma.value = g; f.Lmax.value = L; f.eps.value = "1e-5";
}));

let smBusy = false;
$("#sm-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (smBusy) return;
  const p = readSm(); if (!p) return;
  smBusy = true; $("#sm-run").disabled = true; $("#sm-cancel").hidden = false;
  const stop = timer($("#sm-status"), `Solving truncated MDPs for α = ${p.alpha}, γ = ${p.gamma}, Lmax = ${p.Lmax}`);
  try {
    const m = await run("sm", p);
    stop();
    if (m.result.error) { setStatus($("#sm-status"), "error", "Invalid input: " + m.result.error); return; }
    smLast = { params: p, result: m.result, provenance: provenance() };
    renderSm(m.result);
    setStatus($("#sm-status"), m.result.status === "complete" ? "" : "error", `Done in ${fsec(m.result.elapsed_s)} (engine time). Status: <b>${m.result.status}</b>${m.result.status === "complete" ? "" : " — " + m.result.message}.`);
  } catch (e) { stop(); setStatus($("#sm-status"), "error", errText(e)); }
  finally { smBusy = false; $("#sm-run").disabled = false; $("#sm-cancel").hidden = true; }
});
$("#sm-cancel").addEventListener("click", () => cancelAll("cancelled"));

function renderSm(r) {
  $("#sm-result").hidden = false; $("#sm-policy-card").hidden = false;
  const gain = r.rho_hat - r.alpha, width = r.upper_bound - r.lower_bound;
  $("#sm-rho").textContent = r.rho_hat.toFixed(6);
  $("#sm-alpha").textContent = r.alpha.toFixed(6);
  $("#sm-gain").textContent = `ρ̂ − α = ${gain >= 0 ? "+" : ""}${gain.toFixed(6)}`;
  $("#sm-bounds").textContent = `[${fmt(r.lower_bound, 6)}, ${fmt(r.upper_bound, 6)}]`;
  const tol = Math.max(r.eps, 1e-9);
  let verdict;
  if (gain > r.eps) verdict = badge("ok", `visible gain: ρ̂ − α = ${gain.toFixed(5)} > ε`);
  else if (gain > 1e-9) verdict = badge("warn", "gain of the order of the tolerance ε: not significant");
  else verdict = badge("info", "honest mining is optimal at this precision (ρ̂ = α)");
  $("#sm-badges").innerHTML = [
    r.status === "complete" ? badge("ok", "complete") : badge("bad", "INCOMPLETE: " + r.message),
    verdict,
    badge("info", `optimum certified in an interval of width ${fexp(width, 1)}`),
    Math.abs(r.honest_revenue - r.alpha) < 1e-10 ? badge("ok", "check: honest policy → α") : badge("bad", "honest check failed"),
  ].join("");
  const rows = [
    ["Parameters", `α = ${r.alpha}, γ = ${r.gamma}, Lmax = T = ${r.Lmax}`],
    ["Settings", `ε = ${r.eps}, ε′ = ${r.eps_up}, over-paying reward: ${r.settings.overpay_variant}, solver: ${r.settings.solver}`],
    ["ρ̂ (exact revenue of returned policy)", r.rho_hat],
    ["ρ at the end of the bisection", r.rho_bisect],
    ["Lower bound ρ − ε  /  upper bound", `${fmt(r.lower_bound, 8)}  /  ${fmt(r.upper_bound, 8)}`],
    ["SM1 (Eyal–Sirer) in the same model", fmt(r.sm1_revenue, 8)],
    ["Honest policy revenue (check = α)", fmt(r.honest_revenue, 12)],
    ["Number of states", `${r.n_states_grid} in the grid, ${r.n_states_reachable} reachable, ${r.n_states_recurrent} visited by the policy`],
    ["Bisection steps / value-iteration sweeps", `${r.bisection_steps} / ${r.solver_iterations}`],
    ["Computation time", `${fsec(r.elapsed_s)} (in-browser, Pyodide)`],
    ["Engine", `${r.method}, v${r.engine_version}`],
  ];
  $("#sm-diag").innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
  $("#sm-note").innerHTML = `Interpretation: with this policy the miner obtains ${(100 * r.rho_hat).toFixed(3)} % of the blocks of the main chain instead of ${(100 * r.alpha).toFixed(3)} % with honest mining. ` +
    `Once the difficulty adjusts, this share is proportional to its revenue per unit of time. The optimality statement holds within the truncated model and the bounds shown.`;

  const pts = [["honest α", r.alpha, C.grey, "circle"], ["SM1", r.sm1_revenue, C.aqua, "circle"],
               ["upper bound", r.upper_bound, C.orange, "line-ns-open"], ["optimal ρ̂", r.rho_hat, C.blue, "circle"]];
  Plotly.react("sm-plot-cmp", pts.map(([n, v, c, sym], i) => ({
    x: [v], y: [0], mode: "markers+text", text: [n], textposition: i % 2 ? "bottom center" : "top center",
    marker: { size: sym === "circle" ? 12 : 22, symbol: sym, color: c, line: { color: sym === "circle" ? "#fff" : c, width: 2 } }, textfont: { size: 11, color: C.ink2 },
    hovertemplate: `${n}: %{x:.6f}<extra></extra>`,
  })), baseLayout({ xaxis: { title: "relative revenue", gridcolor: C.grid, zeroline: false }, yaxis: { visible: false, range: [-1, 1] }, margin: { l: 16, r: 16, t: 4, b: 40 } }), PLOT_CFG);

  const G = r.policy_grid, n = G.length;
  let html = "<tr><th>a \\ h</th>" + Array.from({ length: n }, (_, h) => `<th>${h}</th>`).join("") + "</tr>";
  for (let a = 0; a < n; a++) {
    html += `<tr><th>${a}</th>`;
    for (let h = 0; h < n; h++) {
      const cell = G[a][h];
      if (cell.every((c) => c === "*")) { html += `<td class="empty"><div class="cell" title="(${a},${h}) unreachable"></div></td>`; continue; }
      const names = { a: "adopt", o: "override", m: "match", w: "wait", "*": "unreachable" };
      const forks = ["irrelevant", "relevant", "active"];
      const title = cell.map((c, i) => `${forks[i]}: ${names[c]}`).join("\n");
      html += `<td><div class="cell" title="(a=${a}, h=${h})\n${title}">` + cell.map((c) => `<span class="${c === "*" ? "x" : c}">${c}</span>`).join("") + "</div></td>";
    }
    html += "</tr>";
  }
  $("#sm-policy").innerHTML = html;
}

$("#sm-json").addEventListener("click", () => {
  if (!smLast) return;
  download(`selfish_mining_a${smLast.params.alpha}_g${smLast.params.gamma}_L${smLast.params.Lmax}.json`, JSON.stringify(smLast, null, 1), "application/json");
});
$("#sm-csv").addEventListener("click", () => {
  if (!smLast) return;
  const r = smLast.result;
  const head = `# selfish mining policy, ${r.method}, engine v${r.engine_version}, runtime pyodide\n# alpha=${r.alpha}, gamma=${r.gamma}, Lmax=${r.Lmax}, eps=${r.eps}, eps_up=${r.eps_up}, variant=${r.settings.overpay_variant}\n` +
    `# rho_hat=${r.rho_hat}, lower=${r.lower_bound}, upper=${r.upper_bound}, states_recurrent=${r.n_states_recurrent}, elapsed_s=${r.elapsed_s}, exported_at=${smLast.provenance.exported_at}\n`;
  download(`selfish_mining_policy_a${r.alpha}_g${r.gamma}_L${r.Lmax}.csv`, head + rowsToCsv(r.policy_rows), "text/csv");
});
