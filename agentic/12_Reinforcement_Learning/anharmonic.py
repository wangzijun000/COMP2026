"""Dragging a Brownian bead through a non-harmonic trap U(x - lam).

Same MDP as trap.py: N held values lam_1..lam_N on intervals of length dt = tf / N, then a forced jump to dl at tf.
A jump at fixed x costs U(x - lam_new) - U(x - lam_old). Between jumps the bead follows the overdamped Langevin
equation dx = -U'(x - lam) dt + sqrt(2) dW (k_B T = gamma = 1). The bead starts in equilibrium in the trap at 0.

There is no closed form any more. The answer key is the Fokker-Planck equation on a fixed lab-frame grid, written as a
master equation between neighbouring cells with Scharfetter-Gummel rates
    r(i -> i +- 1) = B(U_{i+-1} - U_i) / h^2,    B(z) = z / (e^z - 1),
which satisfy detailed balance with exp(-U) exactly and stay bounded (|U'| / h) where the force is large. Holding the
trap for dt multiplies the density by expm(Q dt). The mean work of a jump is a sum over the same grid, so the whole map
u -> <W> is differentiable (torch), and the open-loop optimum follows from L-BFGS.
"""
import numpy as np
import torch
from scipy.optimize import minimize

torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------------- potentials
class Potential:
    """kind = 'quartic' (U = y^2/2 + p y^4/4, p = alpha) or 'soft' (U = p^2 log cosh(y/p), p = s, force saturating
    at s). p = 0 for 'quartic' and p = inf for 'soft' are both the harmonic trap."""

    def __init__(self, kind, p):
        assert kind in ('quartic', 'soft')
        self.kind, self.p = kind, float(p)
        self.harmonic = (kind == 'quartic' and p == 0) or (kind == 'soft' and np.isinf(p))

    def __repr__(self):
        return f"Potential('{self.kind}', {self.p})"

    @property
    def label(self):
        if self.harmonic:
            return 'harmonic'
        return rf'$\alpha={self.p:g}$' if self.kind == 'quartic' else rf'$s={self.p:g}$'

    def U(self, y):
        xp = torch if isinstance(y, torch.Tensor) else np
        if self.harmonic:
            return 0.5 * y * y
        if self.kind == 'quartic':
            return 0.5 * y * y + 0.25 * self.p * y ** 4
        z = xp.abs(y / self.p)                               # stable log cosh
        return self.p ** 2 * (z + xp.log1p(xp.exp(-2 * z)) - np.log(2.0))

    def force(self, y):
        """-U'(y), numpy."""
        if self.harmonic:
            return -y
        if self.kind == 'quartic':
            return -y - self.p * y ** 3
        return -self.p * np.tanh(y / self.p)


# ---------------------------------------------------------------- grid answer key
class Grid:
    def __init__(self, pot, dl=5.0, h=0.05, L=None):
        if L is None:
            L = 8.0 if pot.kind == 'quartic' or pot.harmonic else max(8.0, 3.0 + 10.0 / pot.p)
        self.pot, self.dl, self.h = pot, dl, h
        self.x = torch.arange(-L, dl + L + h / 2, h)
        self.n = len(self.x)

    def p_eq(self, lam=0.0):
        e = torch.exp(-(self.pot.U(self.x - lam) - self.pot.U(self.x - lam).min()))
        return e / e.sum()

    def generator(self, lam):
        """Q with dp/dt = Q p (columns sum to zero)."""
        U = self.pot.U(self.x - lam)
        d = U[1:] - U[:-1]                                   # U_{i+1} - U_i
        rp = _bernoulli(d) / self.h ** 2                     # i -> i+1
        rm = _bernoulli(-d) / self.h ** 2                    # i+1 -> i
        Q = torch.diag(rp, -1) + torch.diag(rm, 1)
        Q = Q - torch.diag(Q.sum(0))
        return Q

    def mean_work(self, u, N, tf, return_p=False):
        """Exact (on the grid) <W> of an open-loop protocol u (torch, shape (N,))."""
        dt = tf / N
        U = self.pot.U
        p = self.p_eq(0.0)
        lam = torch.zeros(())
        W = torch.zeros(())
        ps = [p]
        for k in range(N):
            W = W + (p * (U(self.x - u[k]) - U(self.x - lam))).sum()
            lam = u[k]
            p = torch.linalg.matrix_exp(self.generator(lam) * dt) @ p
            ps.append(p)
        W = W + (p * (U(self.x - self.dl) - U(self.x - lam))).sum()
        return (W, ps) if return_p else W


def _bernoulli(z):
    small = z.abs() < 1e-6
    zs = torch.where(small, torch.full_like(z, 1.0), z)
    return torch.where(small, 1 - z / 2, zs / torch.expm1(zs))


def grid_work(u, grid, N, tf):
    return float(grid.mean_work(torch.as_tensor(np.asarray(u, float)), N, tf))


def optimal_protocol(grid, N, tf, u0, tol=1e-10):
    """Minimize the grid <W> over u in R^N. Returns u*, W*, scipy result."""
    def f(u):
        ut = torch.tensor(u, requires_grad=True)
        W = grid.mean_work(ut, N, tf)
        W.backward()
        return float(W.detach()), ut.grad.numpy().copy()
    res = minimize(f, np.asarray(u0, float), jac=True, method='L-BFGS-B',
                   options={'maxiter': 500, 'ftol': tol, 'gtol': 1e-8})
    return res.x, res.fun, res


def lag_profile(u, grid, N, tf):
    """Mean bead position after each interval, from the grid densities."""
    _, ps = grid.mean_work(torch.as_tensor(np.asarray(u, float)), N, tf, return_p=True)
    return np.array([float((p * grid.x).sum()) for p in ps])


# ---------------------------------------------------------------- Langevin environment (what the RL agent sees)
def sample_equilibrium(pot, M, rng, lam=0.0):
    """Exact-to-the-grid inverse-CDF sample of exp(-U(x - lam)) on a fine grid."""
    y = np.linspace(-30, 30, 120_001)
    e = np.exp(-(pot.U(y) - pot.U(y).min()))
    c = np.cumsum(e); c /= c[-1]
    return lam + np.interp(rng.random(M), c, y)


def default_sub(pot):
    """Langevin substeps per interval: the stiff trap needs smaller steps (checked against the grid)."""
    return 20 if pot.kind == 'soft' or pot.harmonic else int(round(20 * (1 + 10 * pot.p)))


def run_episodes(policy, M, N, tf, dl, pot, rng, sub=None):
    """Like trap.run_episodes, for any potential. Between jumps: Leimkuhler-Matthews steps of size dt/sub,
    x' = x + F dt + sqrt(dt/2) (xi_n + xi_{n+1}), whose invariant measure is correct to O(dt^2).
    Returns w (M, N+1), X (M, N) positions seen before each action, LP (M, N) lam_prev, A (M, N) actions."""
    sub = sub or default_sub(pot)
    h = tf / N / sub
    x = sample_equilibrium(pot, M, rng)
    lam = np.zeros(M)
    w = np.empty((M, N + 1)); X = np.empty((M, N)); LP = np.empty((M, N)); A = np.empty((M, N))
    xi = rng.standard_normal(M)
    for k in range(N):
        u = np.asarray(policy(k, x, lam), float) * np.ones(M)
        X[:, k], LP[:, k], A[:, k] = x, lam, u
        w[:, k] = pot.U(x - u) - pot.U(x - lam)
        lam = u
        for _ in range(sub):
            xi_new = rng.standard_normal(M)
            x = x + pot.force(x - lam) * h + np.sqrt(h / 2) * (xi + xi_new)
            xi = xi_new
    w[:, N] = pot.U(x - dl) - pot.U(x - lam)
    return w, X, LP, A


# ---------------------------------------------------------------- REINFORCE, open loop (as agents.reinforce_open)
class Adam:
    def __init__(self, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t, self.m, self.v = lr, b1, b2, eps, 0, 0.0, 0.0

    def step(self, p, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g ** 2
        return p + self.lr * (self.m / (1 - self.b1 ** self.t)) / (np.sqrt(self.v / (1 - self.b2 ** self.t)) + self.eps)


def reinforce_open(theta0, pot, grid, N, tf, dl, sigma=0.3, lr=0.02, B=1000, iters=3000, seed=0, eval_every=100):
    """Returns last theta, Polyak average over the second half, rows (iteration, grid <W> of theta)."""
    rng = np.random.default_rng(seed)
    theta = np.array(theta0, float)
    opt = Adam(lr)
    avg = np.zeros(N); n_avg = 0
    curve = []
    for it in range(iters):
        if it % eval_every == 0:
            curve.append((it, grid_work(theta, grid, N, tf)))
        eps = sigma * rng.standard_normal((B, N))
        w, *_ = run_episodes(lambda k, x, lam: theta[k] + eps[:, k], B, N, tf, dl, pot, rng)
        G = -np.cumsum(w[:, ::-1], axis=1)[:, ::-1][:, :N]
        theta = opt.step(theta, ((G - G.mean(0)) * eps / sigma ** 2).mean(0))
        if it >= iters // 2:
            avg += theta; n_avg += 1
    curve.append((iters, grid_work(theta, grid, N, tf)))
    return theta, avg / n_avg, np.array(curve)
