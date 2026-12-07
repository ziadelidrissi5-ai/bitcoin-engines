"""Engine 2 -- optimal selfish mining policy in Bitcoin.

Implementation of Algorithm 1 of

    A. Sapirshtein, Y. Sompolinsky and A. Zohar, "Optimal Selfish Mining
    Strategies in Bitcoin", Financial Cryptography 2016, arXiv:1507.06183.

Model (their Section 2, Table 1).  Decision epochs are block creations.  State
(a, h, fork): attacker / honest chain lengths above the last common block;
fork in {irrelevant, relevant, active} encodes whether *match* is feasible and
whether the honest network is already split.  Actions: adopt, override
(a > h), match (fork = relevant and a >= h), wait.

Objective (eq. 1): the *ratio* of long-run accepted attacker blocks over all
accepted blocks.  It is handled through the parametric reward
w_rho(x, y) = (1 - rho) x - rho y (Proposition 2): rho* is the unique zero of the
optimal average reward v*_rho (decreasing in rho), found by bisection.

Truncation (Section 4.2): at max(a, h) = T only *adopt* is allowed.
* M^T_rho (under-paying)  -> lower bound,
* N^T_rho (over-paying)   -> upper bound; in truncating states the attacker is
  paid the closed-form reward of eq. (7) instead of the adopt reward.

The average-reward MDPs are solved with relative value iteration (own
implementation, aperiodicity transform, span-seminorm stopping rule).  We also
evaluate the final policy *exactly* as a ratio E[r1]/E[r1+r2] under its
stationary distribution, which is a genuine (achievable) revenue and hence a
rigorous lower bound of the optimum of the untruncated model, up to the linear
solver precision.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, asdict

import numpy as np

from . import __version__

ADOPT, OVERRIDE, MATCH, WAIT = 0, 1, 2, 3
ACTION_NAMES = {ADOPT: "adopt", OVERRIDE: "override", MATCH: "match", WAIT: "wait"}
ACTION_LETTER = {ADOPT: "a", OVERRIDE: "o", MATCH: "m", WAIT: "w"}
IRRELEVANT, RELEVANT, ACTIVE = 0, 1, 2
FORK_NAMES = {IRRELEVANT: "irrelevant", RELEVANT: "relevant", ACTIVE: "active"}


class ResourceLimit(Exception):
    """Raised when the iteration / time budget is exhausted."""


# ----------------------------------------------------------------------------
def validate_inputs(alpha, gamma, Lmax, eps, eps_up=None):
    alpha = float(alpha)
    gamma = float(gamma)
    if not (math.isfinite(alpha) and 0.0 < alpha < 0.5):
        raise ValueError("alpha must satisfy 0 < alpha < 1/2")
    if not (math.isfinite(gamma) and 0.0 <= gamma <= 1.0):
        raise ValueError("gamma must satisfy 0 <= gamma <= 1")
    if isinstance(Lmax, bool) or not float(Lmax).is_integer() or int(Lmax) < 3:
        raise ValueError("Lmax must be an integer >= 3")
    eps = float(eps)
    if not (math.isfinite(eps) and 0.0 < eps < 8.0 * alpha):
        raise ValueError("tolerance must satisfy 0 < eps < 8*alpha")
    if eps_up is not None:
        eps_up = float(eps_up)
        if not (math.isfinite(eps_up) and 0.0 < eps_up < 1.0):
            raise ValueError("eps' must satisfy 0 < eps' < 1")
    return alpha, gamma, int(Lmax), eps, eps_up


# ----------------------------------------------------------------------------
# Model construction (Table 1)
# ----------------------------------------------------------------------------
@dataclass
class Model:
    alpha: float
    gamma: float
    T: int
    S: int                 # states in the full grid 3 (T+1)^2
    idx: np.ndarray        # (n_reach,) grid index of each retained state
    a: np.ndarray
    h: np.ndarray
    fork: np.ndarray
    feasible: np.ndarray   # (n, 4) bool, truncation already applied
    succ: np.ndarray       # (n, 4, 3) successor indices (compressed)
    prob: np.ndarray       # (n, 4, 3)
    r1: np.ndarray         # attacker reward on each transition
    r2: np.ndarray         # honest reward on each transition
    E1: np.ndarray         # (n, 4) expected r1
    E2: np.ndarray         # (n, 4) expected r2
    trunc: np.ndarray      # (n,) bool: max(a,h) == T
    init_states: np.ndarray
    init_probs: np.ndarray

    @property
    def n(self):
        return len(self.idx)


def _gid(a, h, f, T):
    return (a * (T + 1) + h) * 3 + f


def build_model(alpha: float, gamma: float, T: int) -> Model:
    """Build the finite state/action/transition/reward arrays of M^T."""
    al, be = alpha, 1.0 - alpha
    S = 3 * (T + 1) ** 2
    A = np.arange(T + 1)
    a_g, h_g, f_g = np.meshgrid(A, A, np.arange(3), indexing="ij")
    a_g, h_g, f_g = a_g.ravel(), h_g.ravel(), f_g.ravel()

    succ = np.zeros((S, 4, 3), dtype=np.int64)
    prob = np.zeros((S, 4, 3))
    r1 = np.zeros((S, 4, 3))
    r2 = np.zeros((S, 4, 3))
    feas = np.zeros((S, 4), dtype=bool)

    X0 = np.array([_gid(1, 0, IRRELEVANT, T), _gid(0, 1, RELEVANT, T)])
    P0 = np.array([al, be])
    trunc = np.maximum(a_g, h_g) >= T

    # -- adopt: always feasible.  Reward (0, h); next state ~ X0
    feas[:, ADOPT] = True
    succ[:, ADOPT, 0], succ[:, ADOPT, 1] = X0
    prob[:, ADOPT, 0], prob[:, ADOPT, 1] = P0
    r2[:, ADOPT, 0] = h_g
    r2[:, ADOPT, 1] = h_g

    inner = ~trunc  # actions other than adopt only below the truncation level

    # -- override: a > h.  (a-h, 0, irrelevant) w.p. alpha, (a-h-1, 1, relevant) w.p. 1-alpha, reward (h+1, 0)
    m = inner & (a_g > h_g)
    feas[m, OVERRIDE] = True
    s = np.where(m)[0]
    succ[s, OVERRIDE, 0] = _gid(a_g[s] - h_g[s], 0, IRRELEVANT, T)
    succ[s, OVERRIDE, 1] = _gid(a_g[s] - h_g[s] - 1, 1, RELEVANT, T)
    prob[s, OVERRIDE, 0], prob[s, OVERRIDE, 1] = al, be
    r1[s, OVERRIDE, 0] = h_g[s] + 1
    r1[s, OVERRIDE, 1] = h_g[s] + 1

    # -- wait in irrelevant / relevant: (a+1, h, irrelevant) w.p. alpha ; (a, h+1, relevant) w.p. 1-alpha
    m = inner & (f_g != ACTIVE)
    feas[m, WAIT] = True
    s = np.where(m)[0]
    succ[s, WAIT, 0] = _gid(a_g[s] + 1, h_g[s], IRRELEVANT, T)
    succ[s, WAIT, 1] = _gid(a_g[s], h_g[s] + 1, RELEVANT, T)
    prob[s, WAIT, 0], prob[s, WAIT, 1] = al, be

    # -- wait in active: same three branches as match (honest network is split)
    # -- match (relevant, a >= h):
    #    (a+1, h, active) alpha, reward 0
    #    (a-h, 1, relevant) gamma(1-alpha), reward (h, 0)
    #    (a, h+1, relevant) (1-gamma)(1-alpha), reward 0
    mm = inner & (((f_g == RELEVANT) & (a_g >= h_g) & (h_g >= 1)))
    ma = inner & (f_g == ACTIVE)
    for act, mask in ((MATCH, mm), (WAIT, ma)):
        feas[mask, act] = True
        s = np.where(mask)[0]
        succ[s, act, 0] = _gid(a_g[s] + 1, h_g[s], ACTIVE, T)
        succ[s, act, 1] = _gid(a_g[s] - h_g[s], 1, RELEVANT, T)
        succ[s, act, 2] = _gid(a_g[s], h_g[s] + 1, RELEVANT, T)
        prob[s, act, 0] = al
        prob[s, act, 1] = gamma * be
        prob[s, act, 2] = (1.0 - gamma) * be
        r1[s, act, 1] = h_g[s]

    # -- keep only states reachable from X0 through feasible actions
    reach = np.zeros(S, dtype=bool)
    frontier = X0.copy()
    reach[frontier] = True
    while len(frontier):
        acts = feas[frontier]                       # (k, 4)
        nxt = succ[frontier]                        # (k, 4, 3)
        pr = prob[frontier] > 0
        sel = nxt[acts[:, :, None] & pr]
        sel = np.unique(sel)
        new = sel[~reach[sel]]
        reach[new] = True
        frontier = new
    idx = np.where(reach)[0]
    remap = -np.ones(S, dtype=np.int64)
    remap[idx] = np.arange(len(idx))

    sc = succ[idx]
    pr = prob[idx]
    sc_c = np.where(pr > 0, remap[sc], 0)  # dummy index 0 where prob is 0 (weight 0)
    E1 = (pr * r1[idx]).sum(axis=2)
    E2 = (pr * r2[idx]).sum(axis=2)

    return Model(alpha, gamma, T, S, idx, a_g[idx], h_g[idx], f_g[idx], feas[idx],
                 sc_c, pr, r1[idx], r2[idx], E1, E2, trunc[idx],
                 remap[X0], P0)


def transition_row_sums(model: Model) -> np.ndarray:
    """Sum of transition probabilities for every admissible (state, action)."""
    s = model.prob.sum(axis=2)
    return s[model.feasible]


# ----------------------------------------------------------------------------
# Over-paying reward of the truncating states (eq. 7 and the h >= a analogue)
# ----------------------------------------------------------------------------
def overpay_reward(alpha, rho, a, h, variant="corrected"):
    """Reward paid in a truncating state (a, h) of the over-paying MDP N^T_rho.

    a >= h: (1 - rho) E[last(a, h)], eq. (7)/(27) of [2].
    h >  a: eq. (28) of [2].  Conditioned on the attacker catching up, [2] uses
    E[a0 | return] = (h - a)/(1 - 2 alpha) for the diagonal meeting point a0.
    Our derivation (Doob h-transform: the conditioned walk has up-probability
    1 - alpha, so it needs (h-a)/(1-2alpha) steps, (h-a)(1-alpha)/(1-2alpha) of
    them attacker blocks) gives a0 = a + (h - a)(1 - alpha)/(1 - 2 alpha) >= h,
    which is larger.  variant="corrected" (default) uses it, so the bonus is a
    valid over-payment; variant="paper" reproduces eq. (28) verbatim.
    """
    al = alpha
    k = al * (1 - al) / (1 - 2 * al) ** 2
    a = np.asarray(a, dtype=float)
    h = np.asarray(h, dtype=float)
    low = (1 - rho) * (k + 0.5 * ((a - h) / (1 - 2 * al) + a + h))
    r = (al / (1 - al)) ** np.maximum(h - a, 0.0)
    if variant == "paper":
        a0 = (h - a) / (1 - 2 * al)
    elif variant == "corrected":
        a0 = a + (h - a) * (1 - al) / (1 - 2 * al)
    else:
        raise ValueError("variant must be 'corrected' or 'paper'")
    up = (1 - r) * (-rho * h) + r * (1 - rho) * (k + a0)
    return np.where(a >= h, low, up)


# ----------------------------------------------------------------------------
# Average-reward solver: relative value iteration
# ----------------------------------------------------------------------------
@dataclass
class SolveInfo:
    gain_lo: float
    gain_hi: float
    value: float
    iterations: int
    converged: bool
    policy: np.ndarray
    h: np.ndarray


def solve_average_reward(model: Model, rho: float, tol: float, *, over_paying=False,
                         overpay_variant="corrected", h0=None, tau=0.9, max_iter=200000, deadline=None):
    """Relative value iteration for the MDP M_rho (or N_rho) of the model.

    Stops when span(Th - h) < tol; then the optimal gain g* lies in
    [min(Th-h), max(Th-h)] (standard bounds for unichain MDPs) and we return
    its midpoint, i.e. a value within tol/2 of the optimum.
    """
    Ew = (1.0 - rho) * model.E1 - rho * model.E2
    if over_paying:
        bonus = overpay_reward(model.alpha, rho, model.a, model.h, overpay_variant)
        Ew = Ew.copy()
        t = model.trunc
        Ew[t, ADOPT] = bonus[t]
    NEG = -1e18
    Ew = np.where(model.feasible, Ew, NEG)
    succ, prob = model.succ, model.prob
    h = np.zeros(model.n) if h0 is None else h0.copy()
    it = 0
    converged = False
    lo = hi = 0.0
    while it < max_iter:
        Q = Ew + (prob * h[succ]).sum(axis=2)
        Th = Q.max(axis=1)
        d = Th - h
        lo, hi = float(d.min()), float(d.max())
        it += 1
        if hi - lo < tol:
            converged = True
            break
        h = (1.0 - tau) * h + tau * Th
        h -= h[0]
        if deadline is not None and (it & 63) == 0 and time.perf_counter() > deadline:
            raise ResourceLimit("time budget exhausted inside the MDP solver")
    Q = Ew + (prob * h[succ]).sum(axis=2)
    pol = Q.argmax(axis=1)
    return SolveInfo(lo, hi, 0.5 * (lo + hi), it, converged, pol, h)


# ----------------------------------------------------------------------------
# Exact evaluation of a policy: ratio of long-run reward rates
# ----------------------------------------------------------------------------
def evaluate_policy(model: Model, policy: np.ndarray):
    """REV(pi) = E_stat[r1] / E_stat[r1 + r2] for a stationary deterministic policy.

    This is the *ratio of cumulative rewards* (renewal-reward / ergodic theorem),
    not an average of instantaneous ratios.  Returns (rev, n_recurrent_states).
    """
    n = model.n
    rows = np.arange(n)
    sc = model.succ[rows, policy]       # (n, 3)
    pr = model.prob[rows, policy]
    e1 = model.E1[rows, policy]
    e2 = model.E2[rows, policy]
    # states reachable from the initial states under the policy
    seen = np.zeros(n, dtype=bool)
    fr = model.init_states.copy()
    seen[fr] = True
    while len(fr):
        nx = np.unique(sc[fr][pr[fr] > 0])
        new = nx[~seen[nx]]
        seen[new] = True
        fr = new
    ids = np.where(seen)[0]
    m = len(ids)
    loc = -np.ones(n, dtype=np.int64)
    loc[ids] = np.arange(m)
    from scipy.sparse import coo_matrix, identity
    from scipy.sparse.linalg import spsolve
    rr, cc, vv = [], [], []
    for j in range(3):
        mask = pr[ids, j] > 0
        rr.append(np.arange(m)[mask])
        cc.append(loc[sc[ids, j][mask]])
        vv.append(pr[ids, j][mask])
    Pm = coo_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
                    shape=(m, m)).tocsr()
    # stationary distribution: pi (P - I) = 0, sum pi = 1 (adopt returns to X0, so unichain)
    A = (Pm - identity(m, format="csr")).T.tolil()
    A[m - 1, :] = np.ones(m)
    b = np.zeros(m)
    b[-1] = 1.0
    pi = spsolve(A.tocsc(), b)
    num = float(pi @ e1[ids])
    den = float(pi @ (e1[ids] + e2[ids]))
    return num / den, m


def honest_policy(model: Model) -> np.ndarray:
    pol = np.full(model.n, WAIT, dtype=np.int64)
    pol[model.h > model.a] = ADOPT
    pol[(model.a > model.h)] = OVERRIDE
    # truncating states only allow adopt
    pol[model.trunc] = ADOPT
    return pol


def sm1_policy(model: Model) -> np.ndarray:
    a, h = model.a, model.h
    pol = np.full(model.n, WAIT, dtype=np.int64)
    pol[h > a] = ADOPT
    pol[(h == a) & (a == 1) & (model.fork == RELEVANT)] = MATCH
    pol[(h == a - 1) & (h >= 1)] = OVERRIDE
    pol[model.trunc] = ADOPT
    return pol


# ----------------------------------------------------------------------------
# Algorithm 1 of [2]
# ----------------------------------------------------------------------------
@dataclass
class SelfishResult:
    alpha: float
    gamma: float
    Lmax: int
    eps: float
    eps_up: float
    status: str
    message: str
    rho_hat: float            # exact revenue of the returned policy (ratio of rates)
    rho_bisect: float         # midpoint of the final bisection interval
    lower_bound: float        # rho - eps   (paper, line 10)
    upper_bound: float        # rho' + 2(u + eps')  (paper, line 14)
    gap_vs_honest: float
    honest_revenue: float
    sm1_revenue: float
    n_states_grid: int
    n_states_reachable: int
    n_states_recurrent: int
    bisection_steps: int
    solver_iterations: int
    elapsed_s: float
    solver_converged: bool
    policy_rows: list = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    engine_version: str = __version__
    method: str = "Sapirshtein, Sompolinsky & Zohar (FC 2016), Algorithm 1"

    def to_dict(self):
        return asdict(self)


def policy_table(model: Model, policy: np.ndarray, only_recurrent=True):
    """List of dict rows: one admissible action per state."""
    rows = []
    rec = _recurrent_mask(model, policy) if only_recurrent else np.ones(model.n, bool)
    order = np.lexsort((model.fork, model.h, model.a))
    for i in order:
        if not rec[i]:
            continue
        rows.append(dict(a=int(model.a[i]), h=int(model.h[i]),
                         fork=FORK_NAMES[int(model.fork[i])],
                         action=ACTION_NAMES[int(policy[i])]))
    return rows


def _recurrent_mask(model, policy):
    n = model.n
    rows = np.arange(n)
    sc = model.succ[rows, policy]
    pr = model.prob[rows, policy]
    seen = np.zeros(n, dtype=bool)
    fr = model.init_states.copy()
    seen[fr] = True
    while len(fr):
        nx = np.unique(sc[fr][pr[fr] > 0])
        new = nx[~seen[nx]]
        seen[new] = True
        fr = new
    return seen


def policy_grid(model: Model, policy: np.ndarray, size=None):
    """Matrix of 3-letter strings as in Table 3 of [2] ('*' = unreachable)."""
    size = size or model.T
    rec = _recurrent_mask(model, policy)
    G = [[["*"] * 3 for _ in range(size + 1)] for _ in range(size + 1)]
    for i in np.where(rec)[0]:
        a_, h_ = int(model.a[i]), int(model.h[i])
        if a_ <= size and h_ <= size:
            G[a_][h_][int(model.fork[i])] = ACTION_LETTER[int(policy[i])]
    return ["".join(c) for r in G for c in r], G


def optimal_policy(alpha, gamma, Lmax=40, eps=1e-5, eps_up=1e-5, *,
                   overpay_variant="corrected", time_limit=None, max_iter=200000, tau=0.9) -> SelfishResult:
    """Algorithm 1 of [2] with truncation T0 = Lmax.

    1. bisection on rho with the under-paying MDP M^T_rho (eps/8-optimal
       values): returns rho and an eps-optimal policy of the truncated model;
    2. one solve of the over-paying MDP N^T_{rho'} at rho' = max(low - eps/4, 0)
       gives the upper bound rho' + 2 (u + eps').
    Time/iteration budget exhaustion yields status 'incomplete' (no exception).
    """
    alpha, gamma, T, eps, eps_up = validate_inputs(alpha, gamma, Lmax, eps, eps_up if eps_up else 1e-5)
    t0 = time.perf_counter()
    deadline = t0 + time_limit if time_limit else None
    model = build_model(alpha, gamma, T)
    honest = evaluate_policy(model, honest_policy(model))[0]
    sm1 = evaluate_policy(model, sm1_policy(model))[0]

    low, high = 0.0, 1.0
    steps = 0
    iters = 0
    all_converged = True
    h_warm = None
    pol = honest_policy(model)
    status, message = "complete", "bisection and over-paying bound completed"
    ub = float("nan")
    try:
        while True:
            rho = 0.5 * (low + high)
            info = solve_average_reward(model, rho, eps / 8.0, h0=h_warm, tau=tau,
                                        max_iter=max_iter, deadline=deadline)
            h_warm = info.h
            steps += 1
            iters += info.iterations
            all_converged &= info.converged
            pol = info.policy
            if info.value > 0:
                low = rho
            else:
                high = rho
            if not (high - low >= eps / 8.0):
                break
        rho_b = rho
        # policy actually returned: policy of M_{rho} at the last bisection point
        rho_prime = max(low - eps / 4.0, 0.0)
        up = solve_average_reward(model, rho_prime, eps_up, over_paying=True,
                                  overpay_variant=overpay_variant, h0=None, tau=tau, max_iter=max_iter, deadline=deadline)
        iters += up.iterations
        all_converged &= up.converged
        # conservative: use the upper end of the certified gain bracket
        ub = rho_prime + 2.0 * (up.gain_hi + eps_up)
    except ResourceLimit as e:
        status, message = "incomplete", str(e)
        rho_b = 0.5 * (low + high)
        all_converged = False
    if status == "complete" and not all_converged:
        status = "incomplete"
        message = "relative value iteration hit max_iter before reaching its tolerance"

    # Use the policy of the converged iteration with the best exact revenue:
    # the one obtained at the bisection midpoint closest to the root.
    rho_hat, n_rec = evaluate_policy(model, pol)
    if rho_hat < honest:       # never return something worse than honest mining
        pol = honest_policy(model)
        rho_hat, n_rec = honest, evaluate_policy(model, pol)[1]
    rows = policy_table(model, pol)
    elapsed = time.perf_counter() - t0
    return SelfishResult(
        alpha=alpha, gamma=gamma, Lmax=T, eps=eps, eps_up=eps_up, status=status,
        message=message, rho_hat=rho_hat, rho_bisect=rho_b,
        lower_bound=rho_b - eps, upper_bound=ub,
        gap_vs_honest=rho_hat - alpha, honest_revenue=honest, sm1_revenue=sm1,
        n_states_grid=model.S, n_states_reachable=model.n, n_states_recurrent=n_rec,
        bisection_steps=steps, solver_iterations=iters, elapsed_s=elapsed,
        solver_converged=all_converged, policy_rows=rows,
        settings=dict(T0=T, eps=eps, eps_up=eps_up, tau=tau, max_iter=max_iter,
                      time_limit=time_limit, overpay_variant=overpay_variant,
                      float="IEEE-754 binary64",
                      solver="relative value iteration (span stopping rule)"),
    ), model, pol


if __name__ == "__main__":  # pragma: no cover
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--gamma", type=float, required=True)
    ap.add_argument("--Lmax", type=int, default=40)
    ap.add_argument("--eps", type=float, default=1e-5)
    a = ap.parse_args()
    r, _, _ = optimal_policy(a.alpha, a.gamma, a.Lmax, a.eps)
    d = r.to_dict()
    d.pop("policy_rows")
    print(json.dumps(d, indent=2))
