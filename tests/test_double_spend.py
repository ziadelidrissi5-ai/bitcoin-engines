"""Tests of engine 1 (critical payment of a double spend)."""
import itertools
import math

import numpy as np
import pytest

from engines.double_spend import (
    ABANDON, CRUSH, TOSS, backward_induction, critical_payment, strategy_grid,
    truncation_beta, validate_inputs,
)

# Table 1 of [1] (Zenodo v2), seven significant digits, computed with delta = 1e-10.
TABLE1 = {
    1: [9.256410, 4.263158, 1.777778, 0.960784, 0.522097],
    2: [78.03606, 21.62549, 5.899192, 2.510695, 1.187780],
    3: [525.1203, 82.66615, 14.25826, 4.980391, 2.070459],
    4: [3215.427, 276.1630, 29.54337, 8.443735, 3.090493],
    6: [110383.4, 2705.759, 102.5331, 19.22927, 5.693999],
    10: [1.104086e8, 212350.3, 870.4797, 66.21845, 12.97801],
}
QS = [0.05, 0.1, 0.2, 0.3, 0.4]


def half_ulp_printed(ref):
    """Half a unit of the last printed digit of a Table 1 entry.

    Table 1 prints seven significant digits, except below 1 where six decimals
    are shown (0.960784, 0.522097)."""
    if ref < 1:
        return 0.5e-6
    return 0.5 * 10 ** (np.floor(np.log10(ref)) - 6)


# ---------------------------------------------------------------- domain
@pytest.mark.parametrize("q,z,delta", [
    (0.0, 1, 1e-6), (0.5, 1, 1e-6), (-0.1, 1, 1e-6), (0.6, 1, 1e-6),
    (float("nan"), 1, 1e-6), (0.1, 0, 1e-6), (0.1, 1.5, 1e-6), (0.1, -2, 1e-6),
    (0.1, 1, 0.0), (0.1, 1, -1e-3), ("abc", 1, 1e-6),
])
def test_domain_rejected(q, z, delta):
    with pytest.raises(ValueError):
        validate_inputs(q, z, delta)


def test_block_reward_domain():
    with pytest.raises(ValueError):
        validate_inputs(0.1, 1, 1e-6, B=0.0)
    r = critical_payment(0.1, 1, 1e-6, B=3.125)
    assert r.v_btc == pytest.approx(3.125 * r.v_n)


# ---------------------------------------------------- terminal conditions
@pytest.mark.parametrize("z,n", [(1, 6), (2, 9), (3, 12)])
def test_horizon_conditions(z, n):
    """On a + h = n the strategy crushes iff a > h >= z, otherwise abandons."""
    pol = backward_induction(0.3, 0.3, z, n, keep_policy_upto=n).policy
    for a in range(n + 1):
        h = n - a
        expected = CRUSH if (a > h >= z) else ABANDON
        assert pol[a, h] == expected


def test_crush_always_taken_and_first_toss():
    pol = strategy_grid(0.3, 3, 0.2, 64, size=30)
    assert pol[0, 0] == TOSS
    for a in range(31):
        for h in range(31 - a):
            if a > h >= 3:
                assert pol[a, h] == CRUSH


def _brute_force_F(theta, q, z, n):
    """max over all deterministic Markov strategies truncated at n (first Toss)."""
    p = 1 - q
    interior = [(a, h) for d in range(1, n) for a in range(d + 1) for h in [d - a]
                if not (a > h >= z)]
    best = -math.inf
    for choice in itertools.product((TOSS, ABANDON), repeat=len(interior)):
        act = dict(zip(interior, choice))
        memo = {}

        def val(a, h):
            if (a, h) in memo:
                return memo[(a, h)]
            if a > h >= z:
                r = (1.0, 0.0)
            elif a + h == n or act[(a, h)] == ABANDON:
                r = (0.0, float(a))
            else:
                P1, L1 = val(a + 1, h)
                P2, L2 = val(a, h + 1)
                r = (q * P1 + p * P2, q * L1 + p * L2)
            memo[(a, h)] = r
            return r

        P1, L1 = val(1, 0)
        P2, L2 = val(0, 1)
        best = max(best, (q * P1 + p * P2) - theta * (q * L1 + p * L2))
    return best


@pytest.mark.parametrize("theta", [0.0, 0.3, 0.9, 2.5])
def test_backward_induction_matches_brute_force(theta):
    q, z, n = 0.35, 1, 5
    ind = backward_induction(theta, q, z, n)
    assert ind.F == pytest.approx(_brute_force_F(theta, q, z, n), abs=1e-14)
    assert ind.F == pytest.approx(ind.P - theta * ind.L, abs=1e-14)


def test_Fn_properties():
    """F_n(0) > 0, F_n strictly decreasing, zero at eta_n."""
    q, z, n = 0.3, 3, 64
    thetas = np.linspace(0, 0.4, 41)
    F = [backward_induction(t, q, z, n).F for t in thetas]
    assert F[0] > 0
    assert all(np.diff(F) < 0)
    r = critical_payment(q, z, 1e-6, n0=64, n_max=64)
    assert backward_induction(r.eta_n, q, z, 64).F == pytest.approx(0, abs=1e-13)
    # Figure 2 of [1]: eta_64 ~ 0.2007874
    assert r.eta_n == pytest.approx(0.2007874, abs=5e-8)


# ------------------------------------------------------------ algorithm
def test_reference_values_assignment():
    """The three values required by the assignment (delta = 1e-6)."""
    for q, z, v in [(0.10, 1, 4.263158), (0.30, 3, 4.980391), (0.40, 6, 5.693999)]:
        r = critical_payment(q, z, 1e-6)
        assert r.status == "complete"
        assert r.beta <= 1e-6
        assert r.v_lower <= r.v_n
        # bracket [v_n/(1+beta), v_n] must contain the published value up to its rounding
        assert r.v_lower - 5e-7 * v <= v <= r.v_n + 5e-7 * v


@pytest.mark.parametrize("z", sorted(TABLE1))
def test_table1_full(z):
    for q, ref in zip(QS, TABLE1[z]):
        r = critical_payment(q, z, 1e-10)
        assert r.status == "complete"
        assert abs(r.v_n - ref) <= half_ulp_printed(ref) * (1 + 1e-9), (q, z, r.v_n)


def test_known_closed_form_and_literature():
    # q = 0.2, z = 1: v* = 16/9 (paper, Section 5)
    assert critical_payment(0.2, 1, 1e-10).v_n == pytest.approx(16 / 9, rel=1e-12)
    # q = 0.01, z = 1: 49.25125628 (paper, Section 5)
    assert critical_payment(0.01, 1, 1e-10).v_n == pytest.approx(49.25125628, rel=1e-9)


def test_lower_bound_prop_2_5():
    for q in [0.05, 0.2, 0.45]:
        r = critical_payment(q, 2, 1e-6)
        assert r.v_n >= q * (1 - 2 * q) * (1 - 1e-12)


def test_monotone_horizons_and_inner_loop():
    r = critical_payment(0.4, 6, 1e-10)
    v = [s["v_n"] for s in r.steps]
    assert all(v[i + 1] <= v[i] * (1 + 1e-14) for i in range(len(v) - 1))
    assert all(s["inner_converged"] for s in r.steps)
    assert r.steps[0]["n"] == 4 * 6 + 20
    assert all(r.steps[i + 1]["n"] == 2 * r.steps[i]["n"] for i in range(len(v) - 1))
    assert r.inductions_total == sum(s["inner_iterations"] for s in r.steps)


def test_beta_formula():
    q, n, th = 0.3, 100, 0.2
    p = 1 - q
    eps = math.sqrt(q / p) * (4 * p * q) ** (n / 2)
    assert truncation_beta(q, n, th) == pytest.approx((1 + n * th) * eps / (q * (p - q) * th))


def test_incomplete_is_flagged():
    r = critical_payment(0.45, 6, 1e-10, n_max=200)
    assert r.status == "incomplete"
    assert r.beta > 1e-10
    assert r.v_lower <= r.v_n
    # the bracket is still valid: the converged value lies inside it
    ref = critical_payment(0.45, 6, 1e-10).v_n
    assert r.v_lower * (1 - 1e-12) <= ref <= r.v_n * (1 + 1e-12)


def test_result_export_contains_parameters():
    d = critical_payment(0.3, 3, 1e-6, B=3.125).to_dict()
    for k in ["q", "z", "delta", "B", "v_n", "v_lower", "beta", "n_final",
              "inductions_total", "elapsed_s", "steps", "engine_version", "settings"]:
        assert k in d
