"""Fast checks of trap.py and agents.py. Run with `pytest -q`."""
import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2

import trap
import agents

N, TF, DL = 20, 2.0, 5.0


def test_quadratic_form_matches_mean_work():
    H, g, c = trap.quadratic_form(N, TF, DL)
    u = np.random.default_rng(0).uniform(-2, 7, (5, N))
    direct = trap.mean_work(u, N, TF, DL)
    quad = 0.5 * np.einsum('bi,ij,bj->b', u, H, u) - u @ g + c
    assert np.allclose(direct, quad, atol=1e-10)


def test_open_loop_optimum_is_ramp_plus_jumps():
    H, _, _ = trap.quadratic_form(N, TF, DL)
    assert np.linalg.eigvalsh(H).min() > 0
    u, W = trap.open_loop_optimum(N, TF, DL)
    d = np.diff(u)
    assert d.max() - d.min() < 1e-12
    assert W >= trap.W_star(TF, DL)
    # scipy cross-check on the same objective
    res = minimize(lambda v: trap.mean_work(v, N, TF, DL), trap.linear_ramp(N, DL), method='BFGS',
                   options={'gtol': 1e-10})
    assert np.abs(res.x - u).max() < 1e-5


def test_excess_falls_as_N_minus_2():
    ex = [trap.open_loop_optimum(n, TF, DL)[1] - trap.W_star(TF, DL) for n in (20, 40, 80)]
    assert ex[0] / ex[1] == pytest.approx(4, rel=0.01)
    assert ex[1] / ex[2] == pytest.approx(4, rel=0.01)


@pytest.mark.parametrize('which', ['linear', 'random'])
def test_simulated_mean_work_and_gaussian_variance(which):
    rng = np.random.default_rng(1)
    u = trap.linear_ramp(N, DL) if which == 'linear' else rng.uniform(0, DL, N)
    M = 100_000
    w, *_ = trap.run_episodes(trap.open_loop(u), M, N, TF, DL, rng)
    W = w.sum(1)
    assert abs(W.mean() - trap.mean_work(u, N, TF, DL)) < 4 * W.std() / np.sqrt(M)
    # Gaussian work: Var W = 2 <W>; the sample variance has relative error sqrt(2/M)
    assert abs(W.var() / (2 * trap.mean_work(u, N, TF, DL)) - 1) < 4 * np.sqrt(2 / M)


def test_bellman_structure():
    G, Wfb, Kuu = trap.bellman(N, TF, DL)
    u, W_ol = trap.open_loop_optimum(N, TF, DL)
    assert Kuu.min() > 0
    assert abs(trap.eval_linear_policy(G, N, TF, DL) - Wfb) < 1e-10
    assert np.abs(G[:, 1]).max() < 1e-12                       # lam_prev does not enter the decision
    assert G[-1, 0] == pytest.approx(0.5) and G[-1, 2] == pytest.approx(DL / 2)
    assert Wfb < W_ol
    # open loop as a (state-blind) linear policy
    G_ol = np.column_stack([np.zeros(N), np.zeros(N), u])
    assert abs(trap.eval_linear_policy(G_ol, N, TF, DL) - W_ol) < 1e-10
    # certainty equivalence: the feedback law along the mean path reproduces u*
    a = trap.ou_a(N, TF); m, lam, path = 0.0, 0.0, []
    for k in range(N):
        lam = G[k, 0] * m + G[k, 1] * lam + G[k, 2]; path.append(lam); m = a * m + (1 - a) * lam
    assert np.abs(np.array(path) - u).max() < 1e-12


def test_simulated_feedback_matches_bellman():
    G, Wfb, _ = trap.bellman(N, TF, DL)
    M = 100_000
    w, *_ = trap.run_episodes(trap.feedback_policy(G), M, N, TF, DL, np.random.default_rng(2))
    W = w.sum(1)
    assert abs(W.mean() - Wfb) < 4 * W.std() / np.sqrt(M)


def test_reinforce_gradient_is_unbiased():
    """E[g_hat] = -(H theta - g): Gaussian smoothing of a quadratic only adds a constant."""
    H, g, _ = trap.quadratic_form(N, TF, DL)
    theta = trap.linear_ramp(N, DL)
    B = 200_000
    est, terms = agents.grad_open(theta, 0.3, B, N, TF, DL, np.random.default_rng(3))
    z = (est + (H @ theta - g)) / (terms.std(0) / np.sqrt(B))
    assert np.sum(z ** 2) < chi2.ppf(0.999, N)


def test_fitted_q_recovers_bellman():
    G, Wfb, _ = trap.bellman(N, TF, DL)
    Gq = agents.fitted_q(N, TF, DL, 100_000, seed=0)
    assert trap.eval_linear_policy(Gq, N, TF, DL) - Wfb < 0.01
    assert np.abs(Gq[:, 1]).max() < 0.05


def test_discrete_mdp_value_iteration():
    mdp = trap.discrete_mdp(0.5, 0.5, N, TF, DL)
    assert np.allclose(mdp['P'].sum(2), 1, atol=1e-12) and abs(mdp['p0'].sum() - 1) < 1e-12
    Q, V = trap.value_iteration(mdp)
    assert abs(trap.eval_tabular(Q.argmin(2), mdp) - V) < 1e-10
    # refining the grid moves the discrete optimum toward the continuous Bellman value
    _, Wfb, _ = trap.bellman(N, TF, DL)
    V2 = trap.value_iteration(trap.discrete_mdp(0.25, 0.25, N, TF, DL))[1]
    assert abs(V2 - Wfb) < abs(V - Wfb)


def test_q_learning_improves_on_open_loop():
    mdp = trap.discrete_mdp(0.5, 0.5, N, TF, DL)
    _, V = trap.value_iteration(mdp)
    Q, n, curve = agents.q_learning(mdp, 1_000_000, seed=0)
    W_ol = trap.open_loop_optimum(N, TF, DL)[1]
    assert curve[-1, 1] < W_ol and curve[-1, 1] >= V - 1e-12
