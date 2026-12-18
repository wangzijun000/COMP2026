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


def run_episodes(policy, M, N, tf, dl, pot, rng, sub=None, restart_noise=False):
    """Like trap.run_episodes, for any potential. Between jumps: Leimkuhler-Matthews steps of size dt/sub,
    x' = x + F dt + sqrt(dt/2) (xi_n + xi_{n+1}), whose invariant measure is correct to O(dt^2).
    A feedback policy should pass restart_noise=True: the scheme reuses xi_n in the next step, so the x the policy
    reads is correlated with the coming kick unless the noise is redrawn at each decision.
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
        if restart_noise:
            xi = rng.standard_normal(M)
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


# ---------------------------------------------------------------- feedback: dynamic programming on the grid
class FeedbackGrid:
    """Optimal feedback for a translated trap, as a 1D dynamic program.

    The work of an episode regroups as
        W = sum_k [U(x_{k-1} - lam_k) - U(x_k - lam_k)] + U(x_N - dl) - U(x_0),
    so lam_{k-1} drops out and the decision at step k needs only x_{k-1}. The cost-to-go obeys
        Phi_N(x) = U(x - dl),   Phi_{k-1}(x) = min_u { U(x - u) + E[-U(x' - u) + Phi_k(x') | x, u] },
    and W_fb = E_eq[Phi_0(x_0) - U(x_0)].

    Lab positions x_i = x0 + i h and trap positions u_j live on one lattice; the bead relative to the trap lives on
    y_m = (m - M) h. One transition matrix T[m', m] = P(y_m -> y_m') over an interval (same Scharfetter-Gummel
    generator, trap at 0) serves every trap position, because the trap only translates. The minimum over u is exact
    among lattice positions. `evaluate` propagates the bead density under any feedback law u_k(x); a law off the
    lattice is played as a mixture of the two neighbouring lattice positions, which makes the evaluation exact for
    that randomized policy, and so never better than the DP."""

    def __init__(self, pot, N, tf, dl=5.0, h=0.05, Lx=None, Ly=None):
        if Ly is None:
            Ly = 8.0 if pot.kind == 'quartic' or pot.harmonic else max(8.0, 3.0 + 10.0 / pot.p)
        if Lx is None:
            Lx = Ly
        self.pot, self.N, self.tf, self.dl, self.h = pot, N, tf, dl, h
        self.M = int(round(Ly / h)); self.ny = 2 * self.M + 1
        self.y = (np.arange(self.ny) - self.M) * h
        i0 = int(round(Lx / h))
        self.x = (np.arange(-i0, int(round((dl + Lx) / h)) + 1)) * h
        self.nx = len(self.x)
        Uy = torch.as_tensor(pot.U(self.y))
        d = Uy[1:] - Uy[:-1]
        Q = torch.diag(_bernoulli(d) / h ** 2, -1) + torch.diag(_bernoulli(-d) / h ** 2, 1)
        Q = Q - torch.diag(Q.sum(0))
        self.T = torch.linalg.matrix_exp(Q * (tf / N)).numpy()
        self.T = np.clip(self.T, 0.0, None)
        self.Uy = pot.U(self.y)
        self.a = self.T.T @ self.Uy                         # E[U(y') | y]
        e = np.exp(-(pot.U(self.x) - pot.U(self.x).min()))
        self.p0 = e / e.sum()
        I, J = np.meshgrid(np.arange(self.nx), np.arange(self.nx), indexing='ij')
        m = I - J + self.M
        self._valid = (m >= 0) & (m < self.ny)
        self._I, self._J, self._m = I[self._valid], J[self._valid], m[self._valid]
        self._Ucur = pot.U(self.x[self._I] - self.x[self._J]) - self.a[self._m]
        self._idx = (np.arange(self.ny)[:, None] - self.M) + np.arange(self.nx)[None, :]   # lab index of x' = y' + u_j

    def _extend(self, Phi):
        """Phi on lab indices self._idx, extrapolated linearly past the ends (only reached with negligible weight)."""
        i = self._idx
        lo, hi = i < 0, i >= self.nx
        out = Phi[np.clip(i, 0, self.nx - 1)]
        out = np.where(lo, Phi[0] + i * (Phi[1] - Phi[0]), out)
        out = np.where(hi, Phi[-1] + (i - self.nx + 1) * (Phi[-1] - Phi[-2]), out)
        return out

    def solve(self):
        """Backward recursion. Sets self.W, self.Phi (N+1, nx), self.j (N, nx) lattice argmin, self.u (N, nx)
        refined by a parabola through the three lattice costs around the minimum."""
        N, nx = self.N, self.nx
        Phi = self.pot.U(self.x - self.dl)
        Phis = [None] * (N + 1); Phis[N] = Phi
        js = np.empty((N, nx), int); us = np.empty((N, nx)); self.Kuu = np.empty((N, nx))
        for k in range(N - 1, -1, -1):
            C = self.T.T @ self._extend(Phi)                 # C[m, j] = E[Phi(x') | y_m, u_j]
            cost = np.full((nx, nx), np.inf)
            cost[self._I, self._J] = self._Ucur + C[self._m, self._J]
            j = np.argmin(cost, axis=1)
            Phi = cost[np.arange(nx), j]
            jc = np.clip(j, 1, nx - 2)
            c0, c1, c2 = (cost[np.arange(nx), jc + s] for s in (-1, 0, 1))
            curv = c0 - 2 * c1 + c2
            ok = np.isfinite(curv) & (curv > 0)
            shift = np.where(ok, 0.5 * (c0 - c2) / np.where(ok, curv, 1.0), 0.0)
            us[k] = self.x[jc] + np.clip(shift, -1, 1) * self.h
            self.Kuu[k] = np.where(ok, curv / self.h ** 2, np.nan)
            js[k] = j
            Phis[k] = Phi
        self.Phi, self.j, self.u = np.array(Phis), js, us
        self.W = float((self.p0 * (Phis[0] - self.pot.U(self.x))).sum())
        return self.W

    # ------------------------------------------------------------ forward evaluation of a feedback law
    def evaluate(self, law, return_p=False):
        """Exact (on the grid) <W> of a feedback law. law(k, x) -> u for decision k = 0..N-1 (torch in, torch out).
        Off-lattice u is played as the mixture of its two lattice neighbours. Differentiable in the law's parameters."""
        x = torch.as_tensor(self.x); T = torch.as_tensor(self.T); a = torch.as_tensor(self.a)
        U = self.pot.U
        nx, ny, M, h, x0 = self.nx, self.ny, self.M, self.h, self.x[0]
        p = torch.as_tensor(self.p0)
        W = -(p * U(x)).sum()
        rows = torch.arange(ny)[:, None] - M
        lost = 0.0; ps = [p]
        for k in range(self.N):
            u = law(k, x)
            s = (u - x0) / h
            j = torch.floor(s.detach()).long()
            f = s - j
            out = torch.zeros(nx + 2 * ny)
            for jj, wt in ((j, 1 - f), (j + 1, f)):
                m = torch.arange(nx) - jj + M
                ok = (m >= 0) & (m < ny)
                mc = m.clamp(0, ny - 1)
                uj = x0 + jj * h
                W = W + (p * wt * torch.where(ok, U(x - uj) - a[mc], torch.zeros(()))).sum()
                vals = T[:, mc] * (p * wt * ok)[None, :]
                tgt = rows + jj[None, :] + ny
                out = out.scatter_add(0, tgt.clamp(0, nx + 2 * ny - 1).reshape(-1), vals.reshape(-1))
            lost += float((out[:ny].sum() + out[ny + nx:].sum()).detach())
            p = out[ny:ny + nx]
            ps.append(p)
        W = W + (p * U(x - self.dl)).sum()
        self.lost = lost
        return (W, ps) if return_p else W

    def dp_law(self, refined=True):
        """The DP policy as a law for `evaluate` and for Langevin runs (linear interpolation in x)."""
        tab = self.u if refined else self.x[self.j]
        xg = self.x
        def law(k, x):
            if isinstance(x, torch.Tensor):
                xv = x.detach().numpy()
                return torch.as_tensor(np.interp(xv, xg, tab[k]))
            return np.interp(x, xg, tab[k])
        return law

    def best_linear(self, g0=None, c0=None, maxiter=300):
        """Best law u_k(x) = g_k x + c_k by L-BFGS on the exact evaluation. Default start: a least-squares fit of the
        DP policy, weighted by the bead density under that policy."""
        N = self.N
        if g0 is None:
            _, ps = self.evaluate(self.dp_law(refined=False), return_p=True)
            g0, c0 = np.empty(N), np.empty(N)
            for k in range(N):
                w = ps[k].numpy(); A = np.stack([self.x, np.ones(self.nx)], 1) * np.sqrt(w)[:, None]
                g0[k], c0[k] = np.linalg.lstsq(A, self.u[k] * np.sqrt(w), rcond=None)[0]
        def f(th):
            t = torch.tensor(th, requires_grad=True)
            W = self.evaluate(lambda k, x: t[k] * x + t[N + k])
            W.backward()
            return float(W.detach()), t.grad.numpy().copy()
        res = minimize(f, np.concatenate([g0, c0]), jac=True, method='L-BFGS-B',
                       options={'maxiter': maxiter, 'ftol': 1e-12, 'gtol': 1e-9})
        return res.x[:N], res.x[N:], res.fun, res


def reinforce_feedback(G0, pot, fgrid, N, tf, dl, sigma=0.3, lr=0.01, B=1000, iters=6000, seed=0, eval_every=100,
                       sub=None):
    """The seed's feedback agent with features (x, 1): Gaussian policy with mean g_k x + c_k. lam_prev is left out
    because the decision provably does not need it. G[k] = (g_k, c_k). Returns last G, Polyak average over the
    second half, rows (iteration, exact grid <W> of the deterministic law)."""
    rng = np.random.default_rng(seed)
    G = np.array(G0, float)
    opt = Adam(lr)
    avg = np.zeros_like(G); n_avg = 0
    curve = []
    def W_of(G):
        Gt = torch.as_tensor(G)
        return float(fgrid.evaluate(lambda k, x: Gt[k, 0] * x + Gt[k, 1]).detach())
    for it in range(iters):
        if it % eval_every == 0:
            curve.append((it, W_of(G)))
        eps = sigma * rng.standard_normal((B, N))
        w, X, _, _ = run_episodes(lambda k, x, lam: G[k, 0] * x + G[k, 1] + eps[:, k], B, N, tf, dl, pot, rng,
                                  sub=sub, restart_noise=True)
        Rt = -np.cumsum(w[:, ::-1], axis=1)[:, ::-1][:, :N]
        A = (Rt - Rt.mean(0)) * eps / sigma ** 2
        G = opt.step(G, np.stack([(A * X).mean(0), A.mean(0)], axis=1))
        if it >= iters // 2:
            avg += G; n_avg += 1
    curve.append((iters, W_of(G)))
    return G, avg / n_avg, np.array(curve)
