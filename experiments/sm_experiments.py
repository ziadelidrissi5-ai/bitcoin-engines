"""Engine 2 experiments: reproduction of [2] (Table 2), exploration of the 12
(alpha, gamma) couples, stability in Lmax and in the solver tolerance, policy maps.

    python -m experiments.sm_experiments            # everything (~15 min on a laptop)
"""
from __future__ import annotations

import sys
import time

import numpy as np

from experiments.common import FIGS, INK2, NEUTRAL, SERIES, metadata, save, style
from engines.selfish_mining import (ACTION_LETTER, build_model, evaluate_policy, optimal_policy,
                                    policy_grid, sm1_policy)


def eyal_sirer(a, g):
    return (a * (1 - a) ** 2 * (4 * a + g * (1 - 2 * a)) - a ** 3) / (1 - a * (1 + (2 - a) * a))


def row(r, **extra):
    d = dict(alpha=r.alpha, gamma=r.gamma, Lmax=r.Lmax, eps=r.eps, rho_hat=r.rho_hat,
             gain=r.rho_hat - r.alpha, lower_bound=r.lower_bound, upper_bound=r.upper_bound,
             sm1=r.sm1_revenue, sm1_closed_form=eyal_sirer(r.alpha, r.gamma),
             states_reachable=r.n_states_reachable, states_recurrent=r.n_states_recurrent,
             bisection_steps=r.bisection_steps, vi_iterations=r.solver_iterations,
             time_s=r.elapsed_s, status=r.status)
    d.update(extra)
    return d


TABLE2 = [  # alpha, SM1, eps-OPT, upper bound   ([2], Table 2, gamma = 0, T = 95, eps = 1e-5)
    (1 / 3, 1 / 3, 0.33705, 0.33707), (0.35, 0.36650, 0.37077, 0.37079),
    (0.375, 0.42118, 0.42600, 0.42604), (0.4, 0.48372, 0.48866, 0.48904),
]


def reproduction():
    rows = []
    for a, sm1_ref, opt_ref, ub_ref in TABLE2:
        r, m, pol = optimal_policy(a, 0.0, 95, 1e-5, overpay_variant="corrected")
        rp, _, _ = optimal_policy(a, 0.0, 95, 1e-5, overpay_variant="paper")
        rows.append(row(r, paper_sm1=sm1_ref, paper_opt=opt_ref, paper_upper=ub_ref,
                        upper_bound_paper_formula=rp.upper_bound,
                        opt_matches_5dp=bool(abs(round(r.rho_hat, 5) - opt_ref) <= 1.01e-5)))
        print(rows[-1], flush=True)
    save("sm_reproduction_table2", rows,
         metadata("sm_experiments.reproduction", T=95, eps=1e-5, eps_up=1e-5, gamma=0.0))


def exploration(T=80):
    rows, pols = [], {}
    for g in (0.0, 0.5, 1.0):
        for a in (0.10, 0.20, 0.30, 0.40):
            r, m, pol = optimal_policy(a, g, T, 1e-5)
            rows.append(row(r))
            pols[(a, g)] = (m, pol)
            print(rows[-1], flush=True)
    df = save("sm_exploration_12", rows, metadata("sm_experiments.exploration", T=T, eps=1e-5))

    plt = style()
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    al = np.linspace(0.0, 0.5, 51)
    ax.plot(al, al, color=NEUTRAL, ls="--", lw=1.2, label="honest mining (ρ = α)")
    for k, g in enumerate((0.0, 0.5, 1.0)):
        d = df[df.gamma == g]
        ax.plot(d.alpha, d.rho_hat, "o-", color=SERIES[k], ms=5, mec="white", mew=1.2,
                label=f"optimal, γ = {g}")
        ax.plot(d.alpha, d.sm1, ":", color=SERIES[k], lw=1.2)
    ax.set_xlabel("attacker hash share α")
    ax.set_ylabel("relative revenue ρ")
    ax.set_xlim(0.08, 0.42)
    ax.set_ylim(0.05, 0.72)
    ax.legend(loc="upper left", fontsize=7.5)
    ax.set_title(f"Optimal relative revenue (Lmax = {T}, ε = 1e-5); dotted: SM1", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(FIGS / "sm_revenue_vs_alpha.png")
    plt.close(fig)

    for a, g in [(0.40, 0.5), (0.30, 0.0)]:
        m, pol = pols[(a, g)]
        policy_map(m, pol, a, g, size=12)


def policy_map(m, pol, a, g, size=12):
    """Table-3-style map: one cell per (a, h), letters for irrelevant/relevant/active."""
    plt = style()
    _, G = policy_grid(m, pol, size)
    colors = {"a": SERIES[1], "o": SERIES[0], "m": SERIES[2], "w": "#e9e8e4", "*": "#ffffff"}
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    ax.grid(False)
    for ai in range(size + 1):
        for hi in range(size + 1):
            cell = G[ai][hi]
            if all(c == "*" for c in cell):
                continue
            for f in range(3):
                c = cell[f]
                ax.add_patch(plt.Rectangle((hi + f / 3, ai), 1 / 3, 1, color=colors[c], lw=0))
            ax.text(hi + 0.5, ai + 0.5, "".join(cell), ha="center", va="center", fontsize=6.3,
                    family="DejaVu Sans Mono", color="#0b0b0b")
            ax.add_patch(plt.Rectangle((hi, ai), 1, 1, fill=False, ec="white", lw=1.5))
    ax.set_xlim(0, size + 1)
    ax.set_ylim(size + 1, 0)
    ax.set_xticks(np.arange(size + 1) + 0.5, range(size + 1))
    ax.set_yticks(np.arange(size + 1) + 0.5, range(size + 1))
    ax.set_xlabel("h (honest branch length)")
    ax.set_ylabel("a (attacker branch length)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=colors[k], label=v) for k, v in
                       [("a", "adopt"), ("o", "override"), ("m", "match"), ("w", "wait")]],
              loc="lower left", ncol=4, fontsize=7.5, bbox_to_anchor=(0, 1.0), frameon=False)
    ax.set_title(f"Optimal policy α={a}, γ={g}: letters = action if fork is irrelevant / relevant / "
                 f"active ('*' unreachable)", fontsize=8, loc="left", pad=22)
    fig.tight_layout()
    fig.savefig(FIGS / f"sm_policy_a{int(a * 100):02d}_g{int(g * 10):02d}.png")
    plt.close(fig)


def policy_diff(m1, p1, m2, p2):
    """Number of states recurrent under both policies whose action differs."""
    from engines.selfish_mining import _recurrent_mask
    k1 = {(int(m1.a[i]), int(m1.h[i]), int(m1.fork[i])): int(p1[i])
          for i in np.where(_recurrent_mask(m1, p1))[0]}
    k2 = {(int(m2.a[i]), int(m2.h[i]), int(m2.fork[i])): int(p2[i])
          for i in np.where(_recurrent_mask(m2, p2))[0]}
    common = set(k1) & set(k2)
    return sum(k1[s] != k2[s] for s in common), len(common)


def stability():
    rows = []
    for a, g in [(0.35, 0.5), (0.40, 0.0)]:
        base = None
        for T in (40, 80, 120):
            r, m, pol = optimal_policy(a, g, T, 1e-5)
            diff, common = policy_diff(base[0], base[1], m, pol) if base else (0, 0)
            rows.append(row(r, study="Lmax", policy_changes_vs_prev=diff, common_states=common,
                            bound_width=r.upper_bound - r.rho_hat))
            base = (m, pol)
            print(rows[-1], flush=True)
        base = None
        for eps in (1e-3, 1e-4, 1e-5, 1e-6):
            r, m, pol = optimal_policy(a, g, 80, eps, eps_up=min(eps, 1e-5))
            diff, common = policy_diff(base[0], base[1], m, pol) if base else (0, 0)
            rows.append(row(r, study="tolerance", policy_changes_vs_prev=diff, common_states=common,
                            bound_width=r.upper_bound - r.rho_hat))
            base = (m, pol)
            print(rows[-1], flush=True)
    save("sm_stability", rows, metadata("sm_experiments.stability"))

    # SM1 in the truncated model vs the closed form (truncation effect alone)
    rr = []
    for a, g in [(0.35, 0.5), (0.40, 0.0)]:
        for T in (40, 80, 120, 160, 200):
            m = build_model(a, g, T)
            v, _ = evaluate_policy(m, sm1_policy(m))
            rr.append(dict(alpha=a, gamma=g, Lmax=T, sm1_truncated=v,
                           sm1_closed_form=eyal_sirer(a, g), gap=v - eyal_sirer(a, g)))
    save("sm_truncation_sm1", rr, metadata("sm_experiments.sm1_truncation"))


if __name__ == "__main__":
    t = time.time()
    parts = sys.argv[1:] or ["reproduction", "exploration", "stability"]
    for p in parts:
        globals()[p]()
    print(f"done in {time.time() - t:.1f}s")
