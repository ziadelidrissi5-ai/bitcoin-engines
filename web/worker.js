/* Web Worker: runs the Python engines (same source files as the local version)
   inside Pyodide, so the page stays responsive and a run can be cancelled by
   terminating the worker. */
const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v0.26.4/full/";
importScripts(PYODIDE_URL + "pyodide.js");

const ENGINE_FILES = ["__init__.py", "double_spend.py", "selfish_mining.py"];

const GLUE = `
import json, math
from engines import __version__
from engines.double_spend import critical_payment, strategy_grid
from engines.selfish_mining import optimal_policy, policy_grid

def _clean(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        return _clean(o.item())
    return o

def run_ds(js):
    p = json.loads(js)
    try:
        r = critical_payment(p["q"], p["z"], p["delta"], p.get("B"),
                             time_limit=p.get("time_limit"), n_max=int(p.get("n_max", 1 << 15)))
    except ValueError as e:
        return json.dumps({"error": str(e)})
    d = r.to_dict()
    size = min(40, r.n_final)
    d["strategy_grid"] = strategy_grid(r.q, r.z, r.eta_n, r.n_final, size=size).tolist()
    d["runtime"] = "pyodide"
    return json.dumps(_clean(d))

def run_sm(js):
    p = json.loads(js)
    try:
        r, m, pol = optimal_policy(p["alpha"], p["gamma"], int(p["Lmax"]), p["eps"],
                                   eps_up=p.get("eps_up", 1e-5),
                                   overpay_variant=p.get("variant", "corrected"),
                                   time_limit=p.get("time_limit"))
    except ValueError as e:
        return json.dumps({"error": str(e)})
    d = r.to_dict()
    _, G = policy_grid(m, pol, min(int(p["Lmax"]), 14))
    d["policy_grid"] = G
    d["runtime"] = "pyodide"
    return json.dumps(_clean(d))
`;

let pyodide = null;

async function init() {
  postMessage({ type: "status", text: "Loading the Python runtime (Pyodide)…" });
  pyodide = await loadPyodide({ indexURL: PYODIDE_URL });
  postMessage({ type: "status", text: "Loading NumPy and SciPy…" });
  await pyodide.loadPackage(["numpy", "scipy"]);
  postMessage({ type: "status", text: "Loading the engines…" });
  pyodide.FS.mkdirTree("/home/pyodide/engines");
  for (const f of ENGINE_FILES) {
    const res = await fetch(`../engines/${f}?v=${Date.now()}`);
    if (!res.ok) throw new Error(`cannot fetch engines/${f} (${res.status})`);
    pyodide.FS.writeFile(`/home/pyodide/engines/${f}`, await res.text());
  }
  await pyodide.runPythonAsync(`import sys\nsys.path.insert(0, "/home/pyodide")\n` + GLUE);
  const version = pyodide.runPython("__version__");
  const np = pyodide.runPython("import numpy, scipy; numpy.__version__ + ' / ' + scipy.__version__");
  postMessage({ type: "ready", version, libs: np, pyodide: pyodide.version });
}

const ready = init().catch((e) => postMessage({ type: "fatal", text: String(e) }));

onmessage = async (ev) => {
  await ready;
  const { id, engine, params } = ev.data;
  const t0 = performance.now();
  try {
    const fn = pyodide.globals.get(engine === "ds" ? "run_ds" : "run_sm");
    const out = fn(JSON.stringify(params));
    fn.destroy();
    const result = JSON.parse(out);
    postMessage({ type: "result", id, engine, result, wall_ms: performance.now() - t0 });
  } catch (e) {
    const msg = String(e);
    const oom = /MemoryError|out of memory|RangeError/i.test(msg);
    postMessage({ type: "error", id, engine, oom, text: msg.split("\n").slice(-3).join("\n") });
  }
};
