"""RL agents for the dragged trap: REINFORCE (open loop and linear feedback) and fitted Q-iteration.

Rewards are r_k = -w_k. Action k (0-based) can only affect w_k..w_N, so the score function of action k is
weighted by the reward-to-go G_k = -sum_{j>=k} w_j, minus a per-step baseline (the batch mean of G_k).
"""
import numpy as np
from trap import run_episodes, mean_work, eval_linear_policy, ou_a


class Adam:
    """Adam for gradient *ascent* on the reward."""
    def __init__(self, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t, self.m, self.v = lr, b1, b2, eps, 0, 0.0, 0.0

    def step(self, p, grad):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        self.v = self.b2 * self.v + (1 - self.b2) * grad ** 2
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        return p + self.lr * mh / (np.sqrt(vh) + self.eps)


def reward_to_go(w, N):
    return -np.cumsum(w[:, ::-1], axis=1)[:, ::-1][:, :N]


# ---------------------------------------------------------------- open loop: lam_{k+1} ~ N(theta_k, sigma^2)
def grad_open(theta, sigma, B, N, tf, dl, rng, to_go=True):
    """One REINFORCE estimate of d E[reward] / d theta, and the per-episode terms (for variance studies)."""
    eps = sigma * rng.standard_normal((B, N))
    w, *_ = run_episodes(lambda k, x, lam: theta[k] + eps[:, k], B, N, tf, dl, rng)
    G = reward_to_go(w, N) if to_go else np.repeat(-w.sum(1, keepdims=True), N, axis=1)
    terms = (G - G.mean(0)) * eps / sigma ** 2
    return terms.mean(0), terms


def reinforce_open(theta0, N, tf, dl, sigma=0.3, lr=0.02, B=1000, iters=3000, seed=0, snapshots=()):
    """Returns last theta, Polyak average over the second half, exact <W> of theta per iteration, snapshots."""
    rng = np.random.default_rng(seed)
    theta = np.array(theta0, float)
    opt = Adam(lr)
    avg = np.zeros(N); n_avg = 0
    curve = np.empty(iters); snaps = {}
    for it in range(iters):
        g, _ = grad_open(theta, sigma, B, N, tf, dl, rng)
        theta = opt.step(theta, g)
        curve[it] = mean_work(theta, N, tf, dl)
        if it >= iters // 2:
            avg += theta; n_avg += 1
        if it in snapshots:
            snaps[it] = theta.copy()
    return theta, avg / n_avg, curve, snaps


# ---------------------------------------------------------------- feedback: lam_{k+1} ~ N(g x + b lam_prev + h, sigma^2)
def reinforce_feedback(G0, N, tf, dl, sigma=0.3, lr=0.01, B=1000, iters=6000, seed=0, curve_every=50,
                       obs_noise=0.0):
    """G[k] = (g_k, b_k, h_k). Returns last G, Polyak average over the second half, the exact <W> of the
    deterministic policy every `curve_every` iterations as rows (it, W), and G at those iterations."""
    rng = np.random.default_rng(seed)
    G = np.array(G0, float)
    opt = Adam(lr)
    avg = np.zeros_like(G); n_avg = 0
    curve, hist = [], []
    for it in range(iters):
        eps = sigma * rng.standard_normal((B, N))
        w, X, LP, _ = run_episodes(lambda k, x, lam: G[k, 0] * x + G[k, 1] * lam + G[k, 2] + eps[:, k],
                                   B, N, tf, dl, rng, obs_noise)
        Rt = reward_to_go(w, N)
        A = (Rt - Rt.mean(0)) * eps / sigma ** 2
        grad = np.stack([(A * X).mean(0), (A * LP).mean(0), A.mean(0)], axis=1)
        G = opt.step(G, grad)
        if it >= iters // 2:
            avg += G; n_avg += 1
        if it % curve_every == 0:
            curve.append((it, eval_linear_policy(G, N, tf, dl)))
            hist.append(G.copy())
    return G, avg / n_avg, np.array(curve), np.array(hist)


# ---------------------------------------------------------------- fitted Q-iteration
def quad_features(x, l, u):
    return np.stack([np.ones_like(x), x, l, u, x * x, l * l, u * u, x * l, x * u, l * u], axis=1)


def greedy_gains(th):
    """argmin_u of Q = th . quad_features(x, l, u): dQ/du = th3 + 2 th6 u + th8 x + th9 l = 0."""
    return np.array([-th[8], -th[9], -th[3]]) / (2 * th[6])


def fitted_q(N, tf, dl, M, seed=0, box=((-3, 8), (-2, 7), (-2, 7))):
    """Backward fitted Q-iteration with exact quadratic features; states and actions drawn uniformly in `box`.
    Returns the greedy linear policy G (N, 3)."""
    rng = np.random.default_rng(seed)
    a = ou_a(N, tf)
    s = np.sqrt(1 - a * a)
    G = np.empty((N, 3))
    th_next = None
    for k in range(N - 1, -1, -1):
        x, l, u = (rng.uniform(lo, hi, M) for lo, hi in box)
        xn = u + (x - u) * a + s * rng.standard_normal(M)
        if th_next is None:                         # after the last action comes the forced jump to dl
            v_next = 0.5 * (xn - dl) ** 2 - 0.5 * (xn - u) ** 2
        else:
            gn = greedy_gains(th_next)
            v_next = quad_features(xn, u, gn[0] * xn + gn[1] * u + gn[2]) @ th_next
        y = 0.5 * (x - u) ** 2 - 0.5 * (x - l) ** 2 + v_next
        th_next, *_ = np.linalg.lstsq(quad_features(x, l, u), y, rcond=None)
        G[k] = greedy_gains(th_next)
    return G


# ---------------------------------------------------------------- tabular Q-learning on the discrete MDP
def greedy_tabular(Q, n):
    """Greedy action among the actions actually tried (unvisited entries still hold their initial 0)."""
    return np.where(n > 0, Q, np.inf).argmin(2)


def q_learning(mdp, episodes, B=2000, eps=0.2, omega=0.7, seed=0, every=250):
    """Watkins Q-learning (cost-minimizing) with epsilon-greedy exploration, sampling transitions from the
    discrete MDP. B episodes run in parallel; all samples hitting a cell in one batch are averaged, with step
    size alpha = m / n^omega (m samples now, n visits so far). Q starts at 0, which is optimistic for costs of
    order a few k_BT and pushes the agent to try every action once. Returns Q, visit counts, and the exact
    discrete-MDP work of the greedy policy as rows (episodes so far, W)."""
    from trap import eval_tabular
    rng = np.random.default_rng(seed)
    X, P, C, N, dl = mdp['X'], mdp['P'], mdp['C'], mdp['N'], mdp['dl']
    nx, nu = P.shape[0], P.shape[1]
    cumP, cum0 = np.cumsum(P, 2), np.cumsum(mdp['p0'])
    Q = np.zeros((N, nx, nu)); n = np.zeros((N, nx, nu)); curve = []
    for b in range(episodes // B):
        i = np.minimum(np.searchsorted(cum0, rng.random(B)), nx - 1)
        for k in range(N):
            j = np.where(rng.random(B) < eps, rng.integers(0, nu, B), Q[k, i].argmin(1))
            i2 = np.minimum((rng.random(B)[:, None] > cumP[i, j]).sum(1), nx - 1)
            if k < N - 1:
                v = np.where(n[k + 1, i2] > 0, Q[k + 1, i2], np.inf).min(1)
                v = np.where(np.isfinite(v), v, 0.0)          # next state never acted in yet
            else:
                v = 0.5 * (X[i2] - dl) ** 2
            y = C[i, j, i2] + v
            flat = i * nu + j
            m = np.bincount(flat, minlength=nx * nu).reshape(nx, nu)
            ysum = np.bincount(flat, weights=y, minlength=nx * nu).reshape(nx, nu)
            hit = m > 0
            n[k][hit] += m[hit]
            Q[k][hit] += np.minimum(1.0, m[hit] / n[k][hit] ** omega) * (ysum[hit] / m[hit] - Q[k][hit])
            i = i2
        if b % every == 0 or b == episodes // B - 1:
            curve.append(((b + 1) * B, eval_tabular(greedy_tabular(Q, n), mdp)))
    return Q, n, np.array(curve)
