"""Check that results exported from the web application (Pyodide) are identical
to the same computation run locally (CPython).

    python -m experiments.check_web_parity results/web_exports/*.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from experiments.common import metadata, save
from engines.double_spend import critical_payment
from engines.selfish_mining import optimal_policy

DS_KEYS = ["v_n", "v_lower", "beta", "n_final", "inductions_total", "P", "L", "status"]
SM_KEYS = ["rho_hat", "rho_bisect", "lower_bound", "upper_bound", "n_states_reachable",
           "n_states_recurrent", "bisection_steps", "solver_iterations", "status"]


def check(path: Path):
    d = json.loads(path.read_text())
    p, web = d["params"], d["result"]
    if "q" in p:
        loc = critical_payment(p["q"], p["z"], p["delta"], p.get("B"),
                               n_max=int(p.get("n_max", 1 << 15))).to_dict()
        keys, engine = DS_KEYS, "double_spend"
    else:
        r, _, _ = optimal_policy(p["alpha"], p["gamma"], int(p["Lmax"]), p["eps"],
                                 eps_up=p.get("eps_up", 1e-5), overpay_variant=p.get("variant", "corrected"))
        loc = r.to_dict()
        keys, engine = SM_KEYS, "selfish_mining"
        same_policy = ({(x["a"], x["h"], x["fork"], x["action"]) for x in web["policy_rows"]}
                       == {(x["a"], x["h"], x["fork"], x["action"]) for x in loc["policy_rows"]})
    rows = []
    for k in keys:
        a, b = web[k], loc[k]
        if isinstance(a, float) or isinstance(b, float):
            rel = abs(a - b) / max(abs(b), 1e-300)
            ok = rel <= 1e-12
        else:
            rel, ok = None, a == b
        rows.append(dict(file=path.name, engine=engine, field=k, web=a, local=b, rel_diff=rel, identical=a == b, ok=ok))
    if engine == "selfish_mining":
        rows.append(dict(file=path.name, engine=engine, field="policy (all recurrent states)", web=len(web["policy_rows"]),
                         local=len(loc["policy_rows"]), rel_diff=None, identical=same_policy, ok=same_policy))
    return rows


if __name__ == "__main__":
    files = [Path(f) for f in sys.argv[1:]] or sorted(Path("results/web_exports").glob("*.json"))
    rows = [r for f in files for r in check(f)]
    for r in rows:
        print(f"{r['file'][:40]:40s} {r['field']:32s} web={r['web']!s:22.22s} local={r['local']!s:22.22s} {'OK' if r['ok'] else 'MISMATCH'}{' (bit-identical)' if r['identical'] else ''}")
    save("web_parity", rows, metadata("check_web_parity", files=[f.name for f in files]))
    sys.exit(0 if all(r["ok"] for r in rows) else 1)
