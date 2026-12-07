"""Engine 1 experiments: reproduction (Table 1 of [1]), exploration (12 cases),
stability (horizon / tolerance / rounding).  Regenerates every CSV/JSON and figure.

    python -m experiments.ds_experiments
"""
from __future__ import annotations

import time

import numpy as np

from experiments.common import FIGS, INK2, NEUTRAL, SERIES, metadata, save, style
from engines.double_spend import (backward_induction, critical_payment, strategy_grid,
                                  truncation_beta, ABANDON, TOSS, CRUSH)

TABLE1 = {
    1: [9.256410, 4.263158, 1.777778, 0.960784, 0.522097],
    2: [78.03606, 21.62549, 5.899192, 2.510695, 1.187780],
    3: [525.1203, 82.66615, 14.25826, 4.980391, 2.070459],
    4: [3215.427, 276.1630, 29.54337, 8.443735, 3.090493],
    6: [110383.4, 2705.759, 102.5331, 19.22927, 5.693999],
    10: [1.104086e8, 212350.3, 870.4797, 66.21845, 12.97801],
}
QS = [0.05, 0.1, 0.2, 0.3, 0.4]


def row(r, **extra):
    d = dict(q=r.q, z=r.z, delta=r.delta, v_n=r.v_n, v_lower=r.v_lower, beta=r.beta,
             n_final=r.n_final, inductions=r.inductions_total, P=r.P, L=r.L,
             time_s=r.elapsed_s, status=r.status)
    d.update(extra)
    return d


def reproduction():
    rows = []
    for z, refs in TABLE1.items():
        for q, ref in zip(QS, refs):
            r = critical_payment(q, z, 1e-10)
            half = 0.5e-6 if ref < 1 else 0.5 * 10 ** (np.floor(np.log10(ref)) - 6)
            rows.append(row(r, published=ref, abs_diff=r.v_n - ref,
                            within_rounding=bool(abs(r.v_n - ref) <= half * (1 + 1e-9))))
    df = save("ds_reproduction_table1", rows, metadata("ds_experiments.reproduction", delta=1e-10))
    print(f"Table 1: {df.within_rounding.sum()}/{len(df)} entries reproduced within printed rounding")
    # the three cases required by the assignment, at delta = 1e-6
    rows = []
    for q, z, ref in [(0.10, 1, 4.263158), (0.30, 3, 4.980391), (0.40, 6, 5.693999)]:
        r = critical_payment(q, z, 1e-6)
        rows.append(row(r, published=ref, rel_diff=(r.v_n - ref) / ref,
                        ref_in_bracket=bool(r.v_lower - 5e-7 * ref <= ref <= r.v_n + 5e-7 * ref)))
    save("ds_reproduction_required", rows, metadata("ds_experiments.reproduction", delta=1e-6))


def exploration():
    rows = []
    for z in (1, 3, 6):
        for q in (0.10, 0.20, 0.30, 0.40):
            rows.append(row(critical_payment(q, z, 1e-6)))
    save("ds_exploration_12", rows, metadata("ds_experiments.exploration", delta=1e-6))
    # dense curves for the figure
    qs = np.round(np.arange(0.04, 0.4801, 0.01), 2)
    curve = []
    for z in (1, 3, 6):
        for q in qs:
            curve.append(row(critical_payment(float(q), z, 1e-6)))
    save("ds_curves", curve, metadata("ds_experiments.exploration.curves", delta=1e-6))

    plt = style()
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for k, z in enumerate((1, 3, 6)):
        c = [d for d in curve if d["z"] == z]
        ax.plot([d["q"] for d in c], [d["v_n"] for d in c], color=SERIES[k], label=f"z = {z}")
        pts = [d for d in rows if d["z"] == z]
        ax.plot([d["q"] for d in pts], [d["v_n"] for d in pts], "o", color=SERIES[k], ms=5,
                mec="white", mew=1.2)
        ax.annotate(f"z = {z}", (c[0]["q"], c[0]["v_n"]), xytext=(4, 0), textcoords="offset points",
                    color=INK2, fontsize=8, va="center")
    ax.set_yscale("log")
    ax.set_xlabel("attacker hash share q")
    ax.set_ylabel("critical payment v* (block rewards)")
    ax.legend(loc="upper right")
    ax.set_title("Critical payment of a double spend, δ = 1e-6 (dots: the 12 required cases)",
                 fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(FIGS / "ds_critical_payment_vs_q.png")
    plt.close(fig)

    # optimal truncated strategy for q = 0.3, z = 3 at the final eta
    r = critical_payment(0.3, 3, 1e-6)
    pol = strategy_grid(0.3, 3, r.eta_n, r.n_final, size=40)
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    import matplotlib.colors as mc
    cmap = mc.ListedColormap(["#ffffff", SERIES[1], "#e9e8e4", SERIES[0]])
    ax.imshow(pol.T + 1, origin="lower", cmap=cmap, vmin=-0.5, vmax=3.5, interpolation="nearest")
    ax.set_xlabel("a (attacker blocks)")
    ax.set_ylabel("h (honest blocks)")
    ax.grid(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SERIES[1], label="Abandon"), Patch(color="#e9e8e4", label="Toss"),
                       Patch(color=SERIES[0], label="Crush")], loc="upper right", fontsize=7,
              frameon=True)
    ax.set_title(f"Optimal truncated strategy, q=0.3, z=3\n(η = 1/v_n, n = {r.n_final}; a+h ≤ 40)",
                 fontsize=8.5, loc="left")
    fig.tight_layout()
    fig.savefig(FIGS / "ds_strategy_q030_z3.png")
    plt.close(fig)


# -- rounding check with 50-digit arithmetic (mpmath) at a fixed horizon --------
def eta_n_mp(q, z, n, dps=50, rtol="1e-40"):
    import mpmath as mp
    mp.mp.dps = dps
    q = mp.mpf(q)
    p = 1 - q
    th = mp.mpf(0)
    k = 0
    while True:
        k += 1
        V = [None] * (n + 1)
        P = [None] * (n + 1)
        L = [None] * (n + 1)
        for a in range(n + 1):
            h = n - a
            if a > h >= z:
                V[a], P[a], L[a] = mp.mpf(1), mp.mpf(1), mp.mpf(0)
            else:
                V[a], P[a], L[a] = -th * a, mp.mpf(0), mp.mpf(a)
        for d in range(n - 1, 0, -1):
            nV, nP, nL = [None] * (d + 1), [None] * (d + 1), [None] * (d + 1)
            for a in range(d + 1):
                h = d - a
                if a > h >= z:
                    nV[a], nP[a], nL[a] = mp.mpf(1), mp.mpf(1), mp.mpf(0)
                    continue
                tv = q * V[a + 1] + p * V[a]
                ab = -th * a
                if tv >= ab:
                    nV[a], nP[a], nL[a] = tv, q * P[a + 1] + p * P[a], q * L[a + 1] + p * L[a]
                else:
                    nV[a], nP[a], nL[a] = ab, mp.mpf(0), mp.mpf(a)
            V, P, L = nV, nP, nL
        Pn = q * P[1] + p * P[0]
        Ln = q * L[1] + p * L[0]
        new = Pn / Ln
        if new - th <= mp.mpf(rtol) * new:
            return new, k
        th = new


def stability():
    rows = []
    meta = metadata("ds_experiments.stability")
    for q, z in [(0.30, 3), (0.40, 6), (0.45, 6)]:
        n0 = 4 * z + 20
        # (i) fixed increasing horizons: value, bound, cost
        n = n0
        ref = critical_payment(q, z, 1e-14, n_max=1 << 18).v_n
        while n <= 16 * n0 * (8 if q >= 0.4 else 2):
            t = time.perf_counter()
            r = critical_payment(q, z, 1e-300, n0=n, n_max=n)
            rows.append(dict(study="horizon", q=q, z=z, n=n, delta=None, inner_rtol=1e-15,
                             v_n=r.v_n, beta=r.beta, v_lower=r.v_lower,
                             rel_dist_to_converged=r.v_n / ref - 1,
                             inductions=r.inductions_total, time_s=time.perf_counter() - t))
            n *= 2
        # (ii) tighter tolerances delta, and a looser inner stopping rule
        for delta in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14):
            for rt in (1e-15, 1e-9):
                r = critical_payment(q, z, delta, inner_rtol=rt, n_max=1 << 18)
                rows.append(dict(study="tolerance", q=q, z=z, n=r.n_final, delta=delta,
                                 inner_rtol=rt, v_n=r.v_n, beta=r.beta, v_lower=r.v_lower,
                                 rel_dist_to_converged=r.v_n / ref - 1,
                                 inductions=r.inductions_total, time_s=r.elapsed_s))
    save("ds_stability", rows, meta)

    # (iii) rounding: float64 vs 50-digit arithmetic at the same horizon
    rr = []
    for q, z, n in [(0.10, 1, 48), (0.30, 3, 128), (0.40, 6, 176)]:
        t = time.perf_counter()
        eta_mp, k = eta_n_mp(q, z, n)
        tm = time.perf_counter() - t
        r = critical_payment(q, z, 1e-300, n0=n, n_max=n)
        rr.append(dict(q=q, z=z, n=n, v_n_float64=r.v_n, v_n_mp50=float(1 / eta_mp),
                       v_n_mp50_str=str(1 / eta_mp)[:22],
                       rel_rounding_error=float((r.eta_n - eta_mp) / eta_mp),
                       inductions_float=r.inductions_total, inductions_mp=k, time_mp_s=tm))
        print(rr[-1])
    save("ds_rounding_check", rr, metadata("ds_experiments.rounding", dps=50))

    plt = style()
    import pandas as pd
    df = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for k, (q, z) in enumerate([(0.30, 3), (0.40, 6), (0.45, 6)]):
        d = df[(df.study == "horizon") & (df.q == q) & (df.z == z)]
        axs[0].semilogy(d.n, d.beta, "o-", color=SERIES[k], label=f"β  q={q}, z={z}", ms=4)
        axs[0].semilogy(d.n, d.rel_dist_to_converged.clip(lower=1e-17), "s--", color=SERIES[k],
                        ms=3, lw=1.2, alpha=0.8)
        axs[1].loglog(d.n, d.time_s, "o-", color=SERIES[k], ms=4, label=f"q={q}, z={z}")
    axs[0].set_xscale("log", base=2)
    axs[0].set_xlabel("horizon n")
    axs[0].set_title("β (solid) vs actual v_n/v*-1 (dashed)", fontsize=8.5, loc="left")
    axs[0].axhline(1e-16, color=NEUTRAL, lw=1, ls=":")
    axs[0].legend(fontsize=7)
    axs[1].set_xlabel("horizon n")
    axs[1].set_ylabel("time (s)")
    axs[1].set_title("Cost of one horizon (Dinkelbach loop)", fontsize=8.5, loc="left")
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "ds_stability.png")
    plt.close(fig)


if __name__ == "__main__":
    t = time.time()
    reproduction()
    exploration()
    stability()
    print(f"done in {time.time() - t:.1f}s")
