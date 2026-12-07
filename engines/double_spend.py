"""Engine 1 -- critical payment of a single double spend.

Implementation of Algorithm 1 of

    C. Grunspan and R. Perez-Marco, "Computing the critical payment of a double
    spend in a few backward inductions", Zenodo v2 (2026),
    doi:10.5281/zenodo.24507474.

Model (Definition 2.1, game HT4(eta)).  States (a, h): blocks of the secret fork
and honest blocks since the payment; start (0, 0).  Actions:

* Toss     -- always available, reward 0, goes to (a+1, h) w.p. q, (a, h+1) w.p. p;
* Crush    -- available iff a > h >= z, reward 1, ends the game;
* Abandon  -- always available, reward -eta*a, ends the game.

The payment is the unit of value and eta = 1/v is the cost of an abandoned block.
F_n(eta) is the best expected gain P - eta*L over strategies truncated at the
horizon a + h = n whose *first action is Toss*.  Its zero eta_n gives
v_n = 1/eta_n, an upper bound of the critical payment v*(q, z), with
v_n / (1 + beta) <= v* <= v_n (Proposition 3.2, exact arithmetic).

Everything here is written by us; the authors' supplementary code was only used
afterwards as an independent comparison (see tests/ and experiments/).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, asdict

import numpy as np

from . import __version__

# Action codes used in policy grids
ABANDON, TOSS, CRUSH = 0, 1, 2
ACTION_NAMES = {ABANDON: "Abandon", TOSS: "Toss", CRUSH: "Crush"}

INNER_RTOL = 1e-15  # inner-loop stop: theta <= (1 + 1e-15) theta'  ([1], Sec. 4)
DEFAULT_DELTA = 1e-6


# ----------------------------------------------------------------------------
# Input validation
# ----------------------------------------------------------------------------
def validate_inputs(q, z, delta, B=None):
    """Raise ValueError with a readable message if an input is out of domain."""
    try:
        q = float(q)
    except (TypeError, ValueError):
        raise ValueError("q must be a number")
    if not (math.isfinite(q) and 0.0 < q < 0.5):
        raise ValueError("q must satisfy 0 < q < 1/2 (attacker is a minority)")
    if isinstance(z, bool) or not float(z).is_integer() or int(z) < 1:
        raise ValueError("z must be an integer >= 1")
    try:
        delta = float(delta)
    except (TypeError, ValueError):
        raise ValueError("delta must be a number")
    if not (math.isfinite(delta) and delta > 0.0):
        raise ValueError("delta must be > 0")
    if B is not None:
        B = float(B)
        if not (math.isfinite(B) and B > 0.0):
            raise ValueError("B (block reward in BTC) must be > 0")
    return q, int(z), delta, B


# ----------------------------------------------------------------------------
# One backward induction (values V, then P and L of the chosen strategy)
# ----------------------------------------------------------------------------
@dataclass
class Induction:
    F: float  # F_n(theta) = q V(1,0) + p V(0,1): first action Toss imposed
    P: float  # success probability of sigma_theta^(n) started with Toss
    L: float  # expected number of abandoned blocks of the same strategy
    policy: np.ndarray | None = None  # optional grid policy[a, h] (-1 = outside)


def backward_induction(theta: float, q: float, z: int, n: int,
                       keep_policy_upto: int = 0) -> Induction:
    """Backward induction at cost ``theta`` on the triangle a + h <= n.

    Horizon (a + h = n): value 1 if Crush is available, -theta*a otherwise.
    Inside: max of Crush (if available), Abandon and Toss; ties between Toss and
    Abandon are resolved in favour of Toss ([1], Sec. 3).  Crush has value 1,
    the largest possible value, so it is always chosen when available.

    The three recursions (V, P, L) are processed antidiagonal by antidiagonal;
    on the antidiagonal d, index i of the arrays is the state (a=i, h=d-i).
    Memory is O(n), time O(n^2).
    """
    p = 1.0 - q
    a = np.arange(n + 1, dtype=np.float64)
    h = n - a
    crush = (a > h) & (h >= z)
    V = np.where(crush, 1.0, -theta * a)
    P = crush.astype(np.float64)
    L = np.where(crush, 0.0, a)

    pol = None
    if keep_policy_upto:
        m = min(keep_policy_upto, n)
        pol = np.full((m + 1, m + 1), -1, dtype=np.int8)
        if n <= m:
            ai = np.arange(n + 1)
            pol[ai, n - ai] = np.where(crush, CRUSH, ABANDON)

    for d in range(n - 1, 0, -1):
        a = np.arange(d + 1, dtype=np.float64)
        h = d - a
        crush = (a > h) & (h >= z)
        # successors on antidiagonal d+1: (a+1, h) -> index a+1, (a, h+1) -> index a
        toss_v = q * V[1:] + p * V[:-1]
        toss_p = q * P[1:] + p * P[:-1]
        toss_l = q * L[1:] + p * L[:-1]
        abandon_v = -theta * a
        take_toss = toss_v >= abandon_v  # tie Toss/Abandon -> Toss
        V = np.where(crush, 1.0, np.where(take_toss, toss_v, abandon_v))
        P = np.where(crush, 1.0, np.where(take_toss, toss_p, 0.0))
        L = np.where(crush, 0.0, np.where(take_toss, toss_l, a))
        if pol is not None and d <= pol.shape[0] - 1:
            ai = np.arange(d + 1)
            pol[ai, d - ai] = np.where(crush, CRUSH, np.where(take_toss, TOSS, ABANDON))

    # State (0, 0): first action Toss imposed (definition of F).
    F = q * V[1] + p * V[0]
    Pn = q * P[1] + p * P[0]
    Ln = q * L[1] + p * L[0]
    if pol is not None:
        pol[0, 0] = TOSS
    return Induction(float(F), float(Pn), float(Ln), pol)


def truncation_eps(q: float, n: int) -> float:
    """epsilon_n = lambda^(1/2) (4pq)^(n/2)  (Proposition 3.2)."""
    p = 1.0 - q
    return math.sqrt(q / p) * math.exp(0.5 * n * math.log(4.0 * p * q))


def truncation_beta(q: float, n: int, theta: float) -> float:
    """beta = (1 + n theta) eps_n / (q (p - q) theta)  (Algorithm 1)."""
    p = 1.0 - q
    return (1.0 + n * theta) * truncation_eps(q, n) / (q * (p - q) * theta)


# ----------------------------------------------------------------------------
# Algorithm 1: Dinkelbach + horizon doubling
# ----------------------------------------------------------------------------
@dataclass
class HorizonStep:
    n: int
    inner_iterations: int
    theta: float
    v_n: float
    beta: float
    P: float
    L: float
    F_residual: float      # F_n(theta') at the last induction (should be ~0)
    inner_gap: float       # (theta - theta') / theta at the last induction
    inner_converged: bool


@dataclass
class DoubleSpendResult:
    q: float
    z: int
    delta: float
    B: float | None
    status: str            # "complete" | "incomplete"
    message: str
    v_n: float             # computed value v_n = 1/theta (upper bound of v*)
    v_lower: float         # v_n / (1 + beta)  (truncation lower bound)
    eta_n: float
    beta: float
    n_final: int
    inductions_total: int
    elapsed_s: float
    P: float
    L: float
    v_btc: float | None
    v_btc_lower: float | None
    steps: list = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    engine_version: str = __version__
    method: str = "Grunspan & Perez-Marco (Zenodo v2), Algorithm 1"

    def to_dict(self):
        return asdict(self)


def critical_payment(q, z, delta=DEFAULT_DELTA, B=None, *,
                     n0=None, inner_rtol=INNER_RTOL, max_inner=200,
                     n_max=1 << 16, time_limit=None) -> DoubleSpendResult:
    """Critical payment v*(q, z) to the relative accuracy delta (Algorithm 1).

    Returns v_n with, in exact arithmetic, v_n/(1+beta) <= v* <= v_n and
    beta <= delta.  If the horizon cap ``n_max`` or ``time_limit`` (seconds)
    stops the doubling first, the result is flagged ``incomplete``; the
    bracket [v_n/(1+beta), v_n] is still valid, only wider than requested.

    Inner loop (Dinkelbach, theta <- P/L): in exact arithmetic it reaches
    eta_n in finitely many steps with theta_{k+1} >= theta_k (Lemma 4.2).
    In floating point we stop as soon as theta <= (1 + inner_rtol) theta',
    i.e. when the relative increase is at the level of a few ulps, as in
    [1, Sec. 4].  ``max_inner`` is a safety net; reaching it is reported.
    """
    q, z, delta, B = validate_inputs(q, z, delta, B)
    p = 1.0 - q
    t0 = time.perf_counter()
    n = int(n0) if n0 is not None else 4 * z + 20
    if n < 2 * z + 1:
        raise ValueError("initial horizon must be >= 2z+1 (Lemma 3.1)")
    theta = 0.0
    total = 0
    steps: list[HorizonStep] = []
    status, message = "complete", "beta <= delta reached"

    while True:
        inner = 0
        converged = False
        while inner < max_inner:
            theta_prev = theta
            ind = backward_induction(theta_prev, q, z, n)
            inner += 1
            total += 1
            theta = ind.P / ind.L
            if theta <= (1.0 + inner_rtol) * theta_prev:
                converged = True
                break
        gap = (theta - theta_prev) / theta
        beta = truncation_beta(q, n, theta)
        steps.append(HorizonStep(n, inner, theta, 1.0 / theta, beta, ind.P, ind.L,
                                 ind.F, gap, converged))
        if not converged:
            status = "incomplete"
            message = f"inner Dinkelbach loop hit max_inner={max_inner} at n={n}"
            break
        if beta <= delta:
            break
        elapsed = time.perf_counter() - t0
        if 2 * n > n_max:
            status = "incomplete"
            message = (f"horizon cap n_max={n_max} reached with beta={beta:.3g} > "
                       f"delta={delta:.3g}; bracket still valid but wider")
            break
        # cost of the next horizon is ~4x the current one
        if time_limit is not None and elapsed * 5.0 > time_limit:
            status = "incomplete"
            message = (f"time budget {time_limit:.0f}s would be exceeded at n={2 * n}; "
                       f"stopped with beta={beta:.3g} > delta={delta:.3g}")
            break
        n *= 2

    elapsed = time.perf_counter() - t0
    v_n = 1.0 / theta
    v_low = v_n / (1.0 + beta)
    return DoubleSpendResult(
        q=q, z=z, delta=delta, B=B, status=status, message=message,
        v_n=v_n, v_lower=v_low, eta_n=theta, beta=beta, n_final=n,
        inductions_total=total, elapsed_s=elapsed, P=ind.P, L=ind.L,
        v_btc=(B * v_n if B is not None else None),
        v_btc_lower=(B * v_low if B is not None else None),
        steps=[asdict(s) for s in steps],
        settings=dict(n0=4 * z + 20 if n0 is None else int(n0), inner_rtol=inner_rtol,
                      max_inner=max_inner, n_max=n_max, time_limit=time_limit,
                      p=p, float="IEEE-754 binary64"),
    )


def strategy_grid(q, z, theta, n, size=40):
    """Optimal truncated strategy sigma_theta^(n) on a + h <= min(n, size).

    Returns an int8 array pol[a, h] with ABANDON/TOSS/CRUSH, -1 outside the
    triangle.  Used for display only.
    """
    q, z, _, _ = validate_inputs(q, z, 1.0)
    return backward_induction(theta, q, z, n, keep_policy_upto=size).policy


def abandon_lag_profile(policy: np.ndarray):
    """For each antidiagonal d, the smallest lag h-a at which Abandon is chosen.

    Returns a list of (d, lag) for antidiagonals that contain an Abandon.
    """
    out = []
    m = policy.shape[0] - 1
    for d in range(1, m + 1):
        lags = [d - 2 * a for a in range(d + 1) if policy[a, d - a] == ABANDON]
        if lags:
            out.append((d, min(lags)))
    return out


if __name__ == "__main__":  # pragma: no cover - CLI convenience
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Critical payment of a double spend")
    ap.add_argument("--q", type=float, required=True)
    ap.add_argument("--z", type=int, required=True)
    ap.add_argument("--delta", type=float, default=DEFAULT_DELTA)
    ap.add_argument("--B", type=float, default=None, help="block reward in BTC")
    args = ap.parse_args()
    r = critical_payment(args.q, args.z, args.delta, args.B)
    d = r.to_dict()
    print(json.dumps(d, indent=2))
