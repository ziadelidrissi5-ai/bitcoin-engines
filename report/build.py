"""Build report/report.pdf from report/report.typ.

Tables and key numbers are generated from results/*.csv into report/generated.typ,
so that the report always matches the experiment outputs.

    python report/build.py
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "report"


def f(x, nd=6):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{nd}f}"


def g(x, sig=7):
    return f"{x:.{sig}g}"


def e(x, nd=1):
    if x == 0:
        return "0"
    m, ex = f"{x:.{nd}e}".split("e")
    return f"{m}·10^({int(ex)})"


def cell(s):
    s = str(s)
    if "·10^(" in s:  # math-mode power of ten
        m, ex = s.split("·10^(")
        return f"[${m} dot 10^({ex}$]"
    return f"[{s}]"


def table(header, rows, cols=None, align=None):
    n = len(header)
    cols = cols or f"({', '.join(['auto'] * n)})"
    align = align or "(" + ", ".join(["left"] + ["right"] * (n - 1)) + ")"
    out = [f"table(columns: {cols}, align: {align}, stroke: none,",
           "  table.hline(stroke: 0.8pt),",
           "  " + ", ".join(f"[*{h}*]" for h in header) + ",",
           "  table.hline(stroke: 0.4pt),"]
    for r in rows:
        out.append("  " + ", ".join(cell(c) for c in r) + ",")
    out.append("  table.hline(stroke: 0.8pt),")
    out.append(")")
    return "\n".join(out)


def main():
    lines = []
    meta = json.loads((R / "ds_exploration_12.json").read_text())["metadata"]
    lines.append(f'#let commit = "{meta["git_commit"]}"')
    lines.append(f'#let pyver = "{meta["python"]}"')
    lines.append(f'#let npver = "{meta["numpy"]}"')
    lines.append(f'#let spver = "{meta["scipy"]}"')

    # ---- engine 1: required reproduction
    d = pd.read_csv(R / "ds_reproduction_required.csv")
    rows = [[f"{r.q:.2f}", int(r.z), f"{r.published:.6f}", g(r.v_n, 10), g(r.v_lower, 10),
             e(r.beta), int(r.n_final), int(r.inductions), f"{r.time_s * 1000:.1f}"] for r in d.itertuples()]
    lines.append("#let tab_ds_repro = " + table(
        ["q", "z", "publié [1]", "$v_n$", "$v_n slash (1+beta)$", "$beta$", "$n$", "ind.", "ms"], rows))
    t1 = pd.read_csv(R / "ds_reproduction_table1.csv")
    lines.append(f"#let ds_t1_ok = {int(t1.within_rounding.sum())}")
    lines.append(f"#let ds_t1_n = {len(t1)}")

    # ---- engine 1: exploration
    d = pd.read_csv(R / "ds_exploration_12.csv")
    rows = []
    for q in sorted(d.q.unique()):
        rr = [f"{q:.2f}"]
        for z in (1, 3, 6):
            x = d[(d.q == q) & (d.z == z)].iloc[0]
            rr += [g(x.v_n, 7), f"{int(x.n_final)} / {int(x.inductions)}"]
        rows.append(rr)
    lines.append("#let tab_ds_explo = " + table(
        ["q", "$v^*$ (z=1)", "n / ind.", "$v^*$ (z=3)", "n / ind.", "$v^*$ (z=6)", "n / ind."], rows))
    lines.append(f"#let ds_explo_maxtime = {d.time_s.max() * 1000:.0f}")

    # ---- engine 1: stability
    s = pd.read_csv(R / "ds_stability.csv")
    rows = []
    for (q, z) in [(0.3, 3), (0.4, 6), (0.45, 6)]:
        x = s[(s.study == "tolerance") & (s.q == q) & (s.z == z) & (s.inner_rtol == 1e-15)]
        for r in x.itertuples():
            if r.delta in (1e-4, 1e-8, 1e-12):
                y = s[(s.study == "tolerance") & (s.q == q) & (s.z == z) & (s.inner_rtol == 1e-9) & (s.delta == r.delta)].iloc[0]
                rows.append([f"{q:.2f}", int(z), e(r.delta, 0), int(r.n), g(r.v_n, 12), e(r.beta),
                             e(abs(r.rel_dist_to_converged)) if r.rel_dist_to_converged != 0 else "0",
                             int(r.inductions), f"{r.time_s * 1000:.0f}", int(y.inductions),
                             e(abs(y.v_n / r.v_n - 1)) if y.v_n != r.v_n else "0"])
    lines.append("#let tab_ds_stab = " + table(
        ["q", "z", "$delta$", "$n$", "$v_n$", "$beta$", "$v_n slash v^*_\"réf\" - 1$", "ind.", "ms",
         "ind. (1e-9)", "écart (1e-9)"], rows))
    rc = pd.read_csv(R / "ds_rounding_check.csv", dtype={"v_n_mp50_str": str})
    rows = [[f"{r.q:.2f}", int(r.z), int(r.n), f"{r.v_n_float64:.16g}", r.v_n_mp50_str[:19], e(r.rel_rounding_error)]
            for r in rc.itertuples()]
    lines.append("#let tab_ds_round = " + table(
        ["q", "z", "$n$", "$v_n$ (binary64)", "$v_n$ (mpmath, 50 chiffres)", "écart relatif"], rows))
    lines.append(f"#let ds_round_max = \"{abs(rc.rel_rounding_error).max():.1e}\"")

    # ---- engine 2: reproduction
    d = pd.read_csv(R / "sm_reproduction_table2.csv")
    rows = [["1/3" if abs(r.alpha - 1 / 3) < 1e-9 else f"{r.alpha:g}", f"{r.paper_sm1:.5f}", f"{r.sm1_closed_form:.5f}",
             f"{r.paper_opt:.5f}", f"{r.rho_hat:.5f}", f"{r.paper_upper:.5f}", f"{r.upper_bound_paper_formula:.5f}",
             f"{r.upper_bound:.5f}", f"{r.time_s:.0f}"] for r in d.itertuples()]
    lines.append(f'#let overpay_maxdiff = "{(d.upper_bound - d.upper_bound_paper_formula).abs().max():.1e}"')
    lines.append("#let tab_sm_repro = " + table(
        ["α", "SM1 [2]", "SM1 (formule)", "ε-OPT [2]", "$hat(rho)$ (nous)", "borne sup. [2]",
         "borne (éq. papier)", "borne (corrigée)", "s"], rows))

    # ---- engine 2: exploration
    d = pd.read_csv(R / "sm_exploration_12.csv")
    rows = []
    for r in d.itertuples():
        width = r.upper_bound - r.lower_bound
        gain = r.rho_hat - r.alpha
        verdict = "gain visible" if gain > width else ("non significatif" if gain > 1e-9 else "honnête optimal")
        rows.append([f"{r.alpha:.2f}", f"{r.gamma:g}", f"{r.rho_hat:.5f}", ("0" if abs(gain) < 1e-12 else f"{gain:+.5f}"), f"{r.sm1:.5f}",
                     f"[{r.lower_bound:.5f}, {r.upper_bound:.5f}]", verdict, int(r.states_recurrent), f"{r.time_s:.1f}"])
    lines.append("#let tab_sm_explo = " + table(
        ["α", "γ", "$hat(rho)$", "$hat(rho) - alpha$", "SM1", "encadrement de l'optimum", "lecture", "états", "s"], rows))

    # ---- engine 2: stability
    s = pd.read_csv(R / "sm_stability.csv")
    rows = []
    for r in s.itertuples():
        param = f"Lmax = {int(r.Lmax)}" if r.study == "Lmax" else f"ε = {r.eps:.0e}"
        rows.append([f"({r.alpha:g}, {r.gamma:g})", param, f"{r.rho_hat:.9f}", f"{r.lower_bound:.6f}",
                     f"{r.upper_bound:.6f}", e(r.upper_bound - r.rho_hat), int(r.states_reachable),
                     f"{int(r.policy_changes_vs_prev)} / {int(r.common_states)}" if r.common_states else "—",
                     f"{r.time_s:.1f}"])
    lines.append("#let tab_sm_stab = " + table(
        ["(α, γ)", "réglage", "$hat(rho)$", "borne inf.", "borne sup.", "sup. − $hat(rho)$", "états",
         "actions modifiées", "s"], rows))
    t = pd.read_csv(R / "sm_truncation_sm1.csv")
    rows = [[f"({r.alpha:g}, {r.gamma:g})", int(r.Lmax), f"{r.sm1_truncated:.9f}", f"{r.sm1_closed_form:.9f}", e(r.gap)]
            for r in t.itertuples()]
    lines.append("#let tab_sm1_trunc = " + table(["(α, γ)", "Lmax", "SM1 tronqué", "SM1 formule", "écart"], rows))

    w = pd.read_csv(R / "web_parity.csv")
    lines.append(f"#let web_n_fields = {len(w)}")
    lines.append(f"#let web_n_ident = {int(w.identical.sum())}")
    lines.append(f"#let web_all_ok = {str(bool(w.ok.all())).lower()}")

    (OUT / "generated.typ").write_text("\n".join(lines) + "\n")
    import typst
    typst.compile(str(OUT / "report.typ"), output=str(OUT / "report.pdf"), root=str(ROOT))
    print("-> report/report.pdf")


if __name__ == "__main__":
    main()
