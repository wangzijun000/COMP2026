"""Brownian particle in a dragged harmonic trap: the environment and every exact result.

Units: stiffness k = friction gamma = k_B T = 1, so U(x, lam) = (x - lam)^2 / 2, time is in units of the
relaxation time and work in k_B T.

Protocol: N intervals of length dt = tf / N. At the start of interval k = 1..N the trap jumps to lam_k and is
held there; at tf it jumps to lam_{N+1} = dl (fixed). A jump at fixed x costs
    w_k = U(x_{k-1}, lam_k) - U(x_{k-1}, lam_{k-1}),      W = sum_{k=1}^{N+1} w_k.
Between jumps the motion is an Ornstein-Uhlenbeck process, integrated exactly:
    x_k = lam_k + (x_{k-1} - lam_k) a + sqrt(1 - a^2) xi,   a = exp(-dt).
The particle starts in equilibrium, x_0 ~ N(0, 1), lam_0 = 0.

In code the action index is 0-based: action k (k = 0..N-1) sets lam_{k+1}.
"""
import numpy as np


def ou_a(N, tf):
    return np.exp(-tf / N)


# ---------------------------------------------------------------- environment
def run_episodes(policy, M, N, tf, dl, rng, obs_noise=0.0):
    """Run M episodes in parallel.

    policy(k, y, lam_prev) -> lam_{k+1}, with y and lam_prev arrays of shape (M,); it may return a scalar.
    y = x + obs_noise * N(0, 1) is the measured position (y = x for a perfect measurement).
    Returns w (M, N+1) per-jump work, X (M, N) the measurements y seen before each action, LP (M, N) lam_prev
    seen before each action, A (M, N) actions taken.
    """
    a = ou_a(N, tf)
    s = np.sqrt(1 - a * a)
    x = rng.standard_normal(M)
    lam = np.zeros(M)
    w = np.empty((M, N + 1)); X = np.empty((M, N)); LP = np.empty((M, N)); A = np.empty((M, N))
    for k in range(N):
        y = x + obs_noise * rng.standard_normal(M) if obs_noise else x
        u = np.asarray(policy(k, y, lam), float) * np.ones(M)
        X[:, k], LP[:, k], A[:, k] = y, lam, u
        w[:, k] = 0.5 * (x - u) ** 2 - 0.5 * (x - lam) ** 2
        lam = u
        x = lam + (x - lam) * a + s * rng.standard_normal(M)
    w[:, N] = 0.5 * (x - dl) ** 2 - 0.5 * (x - lam) ** 2
    return w, X, LP, A


def open_loop(u):
    """Policy that ignores the state: lam_{k+1} = u[k]."""
    return lambda k, x, lam: u[k]


def linear_ramp(N, dl):
    """Constant-speed drag, sampled at interval midpoints."""
    return dl * (np.arange(1, N + 1) - 0.5) / N


# ---------------------------------------------------------------- exact open loop
def mean_work(u, N, tf, dl):
    """Exact <W> of an open-loop protocol u (shape (..., N)). The variance of x stays 1, so only the mean
    m_k = a m_{k-1} + (1 - a) lam_k enters."""
    a = ou_a(N, tf)
    u = np.asarray(u, float)
    m = np.zeros(u.shape[:-1]); lam = np.zeros(u.shape[:-1]); W = np.zeros(u.shape[:-1])
    for k in range(N):
        W += 0.5 * (m - u[..., k]) ** 2 - 0.5 * (m - lam) ** 2
        lam = u[..., k]
        m = a * m + (1 - a) * lam
    return W + 0.5 * (m - dl) ** 2 - 0.5 * (m - lam) ** 2


def quadratic_form(N, tf, dl):
    """<W>(u) = 1/2 u^T H u - g^T u + const, built from the affine maps u -> m and u -> lam."""
    a = ou_a(N, tf)
    Mm = np.zeros((N + 1, N))                 # m_k = Mm[k] @ u, k = 0..N
    for k in range(1, N + 1):
        Mm[k] = a * Mm[k - 1]
        Mm[k, k - 1] += 1 - a
    Lm = np.zeros((N + 2, N)); Lm[1:N + 1] = np.eye(N)   # lam_k = Lm[k] @ u + l0[k], k = 0..N+1
    l0 = np.zeros(N + 2); l0[-1] = dl
    R, r = Mm - Lm[1:], -l0[1:]               # m_{k-1} - lam_k     = R u + r
    Q = Mm - Lm[:-1]                          # m_{k-1} - lam_{k-1} = Q u
    H = R.T @ R - Q.T @ Q
    g = -R.T @ r
    return H, g, 0.5 * r @ r


def open_loop_optimum(N, tf, dl):
    H, g, _ = quadratic_form(N, tf, dl)
    u = np.linalg.solve(H, g)
    return u, mean_work(u, N, tf, dl)


# ---------------------------------------------------------------- continuum (Schmiedl & Seifert 2007)
def W_star(tf, dl):
    return dl ** 2 / (tf + 2)


def W_linear(tf, dl):
    return dl ** 2 / tf * (1 - (1 - np.exp(-tf)) / tf)


def ss_protocol(t, tf, dl):
    """Optimal continuum protocol: jump to c, ramp with slope c, jump to dl at tf."""
    c = dl / (tf + 2)
    return np.where(t <= 0, 0.0, np.where(t >= tf, dl, c * (1 + t)))


# ---------------------------------------------------------------- exact feedback: Bellman
def bellman(N, tf, dl):
    """Exact optimal feedback policy for state z = (x, lam_prev, 1), action u = lam_k.

    V_k(z) = 1/2 z^T P_k z + c_k. Returns gains (N, 3) with u = gains[k] @ z, the expected optimal work
    E_{x0} V_0(x0, 0), and the u^2 coefficient K_uu at each step (must be > 0 for the minimum to exist).
    """
    a = ou_a(N, tf)
    s2 = 1 - a * a
    e_t = np.array([1.0, 0.0, -dl])           # x - dl
    e_p = np.array([1.0, -1.0, 0.0])          # x - lam_prev
    h = np.array([1.0, 0.0, 0.0])             # x
    P = np.outer(e_t, e_t) - np.outer(e_p, e_p)   # terminal: forced jump to dl
    c = 0.0
    FG = np.array([[a, 0, 0, 1 - a],           # z' = FG @ (z, u) + noise in x
                   [0, 0, 0, 1],
                   [0, 0, 1, 0.0]])
    gains = np.empty((N, 3)); Kuu = np.empty(N)
    for k in range(N - 1, -1, -1):
        c += 0.5 * s2 * P[0, 0]
        K = FG.T @ P @ FG                      # 1/2 [z;u]^T K [z;u]
        K[:3, :3] += np.outer(h, h) - np.outer(e_p, e_p)   # stage cost 1/2 (x-u)^2 - 1/2 (x-lam_prev)^2
        K[:3, 3] -= h; K[3, :3] -= h; K[3, 3] += 1
        Kuu[k] = K[3, 3]
        gains[k] = -K[3, :3] / K[3, 3]
        P = K[:3, :3] - np.outer(K[:3, 3], K[3, :3]) / K[3, 3]
    W = 0.5 * (P[0, 0] + P[2, 2]) + c          # x0 ~ N(0,1), lam0 = 0
    return gains, W, Kuu


def feedback_policy(G):
    """lam_{k+1} = g_k x + b_k lam_prev + h_k with G[k] = (g_k, b_k, h_k)."""
    return lambda k, x, lam: G[k, 0] * x + G[k, 1] * lam + G[k, 2]


def eval_linear_policy(G, N, tf, dl):
    """Exact expected work of a deterministic linear policy, by propagating the Gaussian (x, lam_prev)."""
    a = ou_a(N, tf)
    s2 = 1 - a * a
    mu = np.zeros(2); S = np.diag([1.0, 0.0])

    def E(v, c):                               # E[(v.(x,lam) + c)^2 / 2]
        return 0.5 * ((v @ mu + c) ** 2 + v @ S @ v)

    W = 0.0
    for g, b, hh in G:
        W += E(np.array([1 - g, -b]), -hh) - E(np.array([1.0, -1.0]), 0.0)
        T = np.array([[a + (1 - a) * g, (1 - a) * b], [g, b]])
        mu = T @ mu + np.array([(1 - a) * hh, hh])
        S = T @ S @ T.T + np.diag([s2, 0.0])
    return W + E(np.array([1.0, 0.0]), -dl) - E(np.array([1.0, -1.0]), 0.0)


# ---------------------------------------------------------------- discrete MDP (for tabular RL)
# State (k, x on grid X), action u on grid U. Regroup the work so each reward depends only on (x, u, x'):
#   W = -x_0^2/2 + sum_k c(x_{k-1}, lam_k, x_k) + (x_N - dl)^2/2,   c(x, u, x') = (x-u)^2/2 - (x'-u)^2/2.
# (The sum telescopes back to sum_k w_k.) lam_prev then drops out of the state entirely.
_erf = np.frompyfunc(__import__('math').erf, 1, 1)


def _Phi(z):
    return 0.5 * (1 + _erf(np.asarray(z) / np.sqrt(2)).astype(float))


def discrete_mdp(dx, du, N, tf, dl, xr=(-3.5, 8.0), ur=(-1.0, 6.5)):
    """x snapped to the nearest grid point after every OU step. Returns dict with grids X, U, transition
    P[i, j, i'] = P(x' = X[i'] | x = X[i], u = U[j]) (exact Gaussian bin masses), cost C[i, j, i'], and the
    initial distribution p0 (equilibrium N(0, 1) binned)."""
    a = ou_a(N, tf)
    s = np.sqrt(1 - a * a)
    X = np.arange(xr[0], xr[1] + 1e-9, dx)
    U = np.arange(ur[0], ur[1] + 1e-9, du)
    edges = np.concatenate([[-np.inf], 0.5 * (X[1:] + X[:-1]), [np.inf]])
    mu = U[None, :] + (X[:, None] - U[None, :]) * a
    P = np.diff(_Phi((edges[None, None, :] - mu[:, :, None]) / s), axis=2)
    C = 0.5 * (X[:, None, None] - U[None, :, None]) ** 2 - 0.5 * (X[None, None, :] - U[None, :, None]) ** 2
    return dict(X=X, U=U, P=P, C=C, p0=np.diff(_Phi(edges)), N=N, dl=dl, edges=edges[1:-1])


def value_iteration(mdp):
    """Exact Q*[k, i, j] (expected remaining work, excluding the constant -x_0^2/2) and the optimal value."""
    X, P, C, N, dl = mdp['X'], mdp['P'], mdp['C'], mdp['N'], mdp['dl']
    Q = np.empty((N, len(X), len(mdp['U'])))
    V = 0.5 * (X - dl) ** 2                        # forced jump after the last action
    for k in range(N - 1, -1, -1):
        Q[k] = np.einsum('iuj,iuj->iu', P, C + V[None, None, :])
        V = Q[k].min(1)
    p0 = mdp['p0']
    return Q, -0.5 * p0 @ X ** 2 + p0 @ V


def eval_tabular(pol, mdp):
    """Exact expected work, in the discrete MDP, of a deterministic tabular policy pol[k, i] -> action index."""
    X, P, C, p = mdp['X'], mdp['P'], mdp['C'], mdp['p0'].copy()
    W = -0.5 * p @ X ** 2
    rows = np.arange(len(X))
    for k in range(mdp['N']):
        Pk, Ck = P[rows, pol[k]], C[rows, pol[k]]
        W += p @ np.sum(Pk * Ck, 1)
        p = p @ Pk
    return W + p @ (0.5 * (X - mdp['dl']) ** 2)


def tabular_policy(pol, mdp):
    """Use a tabular policy in the continuous environment: snap the measured x to the nearest grid point."""
    U, edges = mdp['U'], mdp['edges']
    return lambda k, x, lam: U[pol[k][np.searchsorted(edges, x)]]
