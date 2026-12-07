"""Tests of engine 2 (optimal selfish mining, Sapirshtein et al.)."""
import numpy as np
import pytest

from engines.selfish_mining import (
    ACTIVE, ADOPT, MATCH, OVERRIDE, RELEVANT, WAIT, build_model, evaluate_policy,
    honest_policy, optimal_policy, overpay_reward, sm1_policy, transition_row_sums,
    validate_inputs,
)


def eyal_sirer(a, g):
    """Closed-form revenue of SM1 (Eyal & Sirer, 2014)."""
    return (a * (1 - a) ** 2 * (4 * a + g * (1 - 2 * a)) - a ** 3) / (1 - a * (1 + (2 - a) * a))


# ---------------------------------------------------------------- domain
@pytest.mark.parametrize("alpha,gamma,L,eps", [
    (0.0, 0.5, 20, 1e-4), (0.5, 0.5, 20, 1e-4), (0.3, -0.1, 20, 1e-4),
    (0.3, 1.1, 20, 1e-4), (0.3, 0.5, 2, 1e-4), (0.3, 0.5, 20.5, 1e-4),
    (0.3, 0.5, 20, 0.0), (0.3, 0.5, 20, 5.0), (float("nan"), 0.5, 20, 1e-4),
])
def test_domain_rejected(alpha, gamma, L, eps):
    with pytest.raises(ValueError):
        validate_inputs(alpha, gamma, L, eps)


# ---------------------------------------------------- transition matrix
@pytest.mark.parametrize("alpha,gamma,T", [(0.1, 0.0, 15), (0.35, 0.5, 25), (0.45, 1.0, 30)])
def test_transition_rows_sum_to_one(alpha, gamma, T):
    m = build_model(alpha, gamma, T)
    s = transition_row_sums(m)
    assert np.allclose(s, 1.0, atol=1e-14)
    assert (m.prob >= 0).all()
    # successors stay inside the retained state space
    assert m.succ.min() >= 0 and m.succ.max() < m.n


def test_action_admissibility():
    m = build_model(0.3, 0.5, 20)
    F = m.feasible
    assert F[:, ADOPT].all()
    assert not F[m.a <= m.h, OVERRIDE].any()
    assert not F[(m.fork != RELEVANT) | (m.a < m.h), MATCH].any()
    # truncation: only adopt where max(a, h) = T
    assert not F[m.trunc][:, [OVERRIDE, MATCH, WAIT]].any()
    # active states: wait available below T, match never
    act = (m.fork == ACTIVE) & ~m.trunc
    assert F[act, WAIT].all()
    assert m.n > 0 and (m.a <= 20).all() and (m.h <= 20).all()


def test_optimal_policy_is_admissible():
    r, m, pol = optimal_policy(0.35, 0.5, 25, 1e-4)
    assert m.feasible[np.arange(m.n), pol].all()
    for row in r.policy_rows:
        if row["action"] == "override":
            assert row["a"] > row["h"]
        if row["action"] == "match":
            assert row["fork"] == "relevant" and row["a"] >= row["h"]


# ------------------------------------------------------ known revenues
@pytest.mark.parametrize("alpha", [0.1, 0.25, 0.4, 0.49])
@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0])
def test_honest_mining_revenue_is_alpha(alpha, gamma):
    m = build_model(alpha, gamma, 20)
    rev, _ = evaluate_policy(m, honest_policy(m))
    assert rev == pytest.approx(alpha, abs=1e-12)


@pytest.mark.parametrize("alpha,gamma,T", [(0.25, 1.0, 100), (1 / 3, 0.0, 120),
                                           (0.35, 0.5, 140), (0.4, 0.5, 260)])
def test_sm1_matches_eyal_sirer(alpha, gamma, T):
    """SM1 evaluated in the truncated MDP converges to the closed form as T grows.

    The gap is due to the forced adopt at a = T during long leads; it decays
    geometrically in T, more slowly when alpha is close to 1/2.
    """
    m = build_model(alpha, gamma, T)
    rev, _ = evaluate_policy(m, sm1_policy(m))
    assert rev <= eyal_sirer(alpha, gamma) + 1e-12
    assert rev == pytest.approx(eyal_sirer(alpha, gamma), abs=2e-6)


def test_overpay_bonus_dominates_adopt():
    """The over-paying reward is never smaller than the adopt reward -rho*h."""
    for alpha in [0.1, 0.3, 0.45]:
        for rho in [0.0, 0.3, 0.6]:
            a = np.arange(0, 41)
            for h in [0, 10, 40]:
                b = overpay_reward(alpha, rho, a, np.full_like(a, h))
                assert (b >= -rho * h - 1e-12).all()


# ------------------------------------------------------- optimisation
def test_small_alpha_honest_is_optimal():
    r, _, _ = optimal_policy(0.1, 0.0, 30, 1e-5)
    assert r.rho_hat == pytest.approx(0.1, abs=1e-5)
    assert r.lower_bound <= r.rho_hat <= r.upper_bound


def test_bounds_and_proposition_1():
    for g in [0.0, 1.0]:
        r, _, _ = optimal_policy(0.3, g, 40, 1e-5)
        assert r.status == "complete"
        assert r.lower_bound <= r.rho_hat + 1e-12
        assert r.rho_hat <= r.upper_bound
        assert r.rho_hat >= r.sm1_revenue - 1e-9       # at least as good as SM1
        assert r.rho_hat <= 0.3 / 0.7 + 1e-9           # Proposition 1 of [2]


# Table 2 of [2] (gamma = 0, T = 95, eps = 1e-5), 5 decimals
TABLE2 = [(1 / 3, 0.33705), (0.35, 0.37077), (0.375, 0.42600), (0.4, 0.48866)]


@pytest.mark.slow
@pytest.mark.parametrize("alpha,ref", TABLE2)
def test_reproduce_table2(alpha, ref):
    r, _, _ = optimal_policy(alpha, 0.0, 95, 1e-5)
    assert r.status == "complete"
    assert round(r.rho_hat, 5) == pytest.approx(ref, abs=1.01e-5)
