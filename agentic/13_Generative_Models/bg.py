"""Brownian particle in a 2D double well: potential, exact free energies, Langevin, reweighting.

E(x, y) = a (x^2 - 1)^2 + c s(x) + 1/2 exp(-lam s(x)) y^2,   s(x) = tanh x.
Units k_B T = 1 at beta = 1, friction 1.  Well A is x < 0, well B is x > 0.
"""
import numpy as np
import torch

torch.set_default_dtype(torch.float64)
A, C, LAM = 8.0, 1.0, 1.0


def solvent_k(m):
    """Stiffnesses of m extra harmonic 'solvent' modes, log-spaced from 1/4 to 4."""
    return np.logspace(-np.log10(4), np.log10(4), m) if m > 1 else np.ones(m)


def energy(r, a=A, c=C, lam=LAM):
    """E for configurations r of shape (n, d), torch. Components 2.. are harmonic solvent modes."""
    x, y = r[:, 0], r[:, 1]
    s = torch.tanh(x)
    k = torch.tensor(solvent_k(r.shape[1] - 2))
    return a * (x**2 - 1)**2 + c * s + 0.5 * torch.exp(-lam * s) * y**2 + 0.5 * (k * r[:, 2:]**2).sum(1)


def force(x, y, a=A, c=C, lam=LAM):
    """-grad E in 2D, numpy."""
    s = np.tanh(x)
    ds, k = 1 - s**2, np.exp(-lam * s)
    fx = -(4 * a * x * (x**2 - 1) + c * ds - 0.5 * lam * ds * k * y**2)
    return fx, -k * y


# ------------------------------------------------------------------ exact side
XQ = np.linspace(-4, 4, 200000)  # even count, so x = 0 is not a node


def marginal_weight(x, beta=1.0, a=A, c=C, lam=LAM):
    """Integral over y of exp(-beta E): the unnormalized marginal density of x."""
    s = np.tanh(x)
    return np.exp(-beta * (a * (x**2 - 1)**2 + c * s)) * np.sqrt(2 * np.pi * np.exp(lam * s) / beta)


def exact(beta=1.0, a=A, c=C, lam=LAM, dim=2):
    """ln Z, ln Z_A, ln Z_B, Delta F = F_B - F_A and p_B by 1D quadrature."""
    w, dx = marginal_weight(XQ, beta, a, c, lam), XQ[1] - XQ[0]
    ZA, ZB = w[XQ < 0].sum() * dx, w[XQ > 0].sum() * dx
    extra = 0.5 * np.log(2 * np.pi / (beta * solvent_k(dim - 2))).sum()  # the solvent modes
    return dict(lnZ=np.log(ZA + ZB) + extra, lnZA=np.log(ZA) + extra, lnZB=np.log(ZB) + extra,
                dF=-np.log(ZB / ZA) / beta, pB=ZB / (ZA + ZB))


def well_A_averages(beta=1.0, a=A, c=C, lam=LAM):
    """Exact <x> and <y^2> conditioned on x < 0 (y | x is Gaussian with variance e^{lam s}/beta)."""
    x = XQ[XQ < 0]
    w = marginal_weight(x, beta, a, c, lam)
    return (w * x).sum() / w.sum(), (w * np.exp(lam * np.tanh(x)) / beta).sum() / w.sum()


def pmf(x, beta=1.0, a=A, c=C, lam=LAM):
    """Free-energy profile F(x) = -T ln p(x), with p(x) the normalized marginal density."""
    return -(np.log(marginal_weight(x, beta, a, c, lam)) - exact(beta, a, c, lam)['lnZ']) / beta


def grid(xlim=2.2, ylim=12.0, nx=881, ny=1201):
    """Rectangular grid as an (N, 2) tensor, plus its X, Y arrays and the cell area."""
    x, y = np.linspace(-xlim, xlim, nx), np.linspace(-ylim, ylim, ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    return torch.tensor(np.stack([X.ravel(), Y.ravel()], 1)), X, Y, (x[1] - x[0]) * (y[1] - y[0])


def grid_stats(lp, lq, X, dA):
    """Exact integrals on the grid from log p and log q (flat arrays matching X.ravel())."""
    p, q = np.exp(lp), np.exp(lq)
    return dict(int_q=q.sum() * dA, qB=q[X.ravel() > 0].sum() * dA,
                kl_qp=(q * (lq - lp)).sum() * dA, kl_pq=(p * (lp - lq)).sum() * dA,
                int_p2q=np.exp(2 * lp - lq).sum() * dA)


# ------------------------------------------------------------------ Langevin
def langevin(r0, nsteps, dt, rng, beta=1.0, a=A, c=C, lam=LAM, every=20):
    """Overdamped Euler-Maruyama for M walkers, r0 of shape (M, 2). Returns (nsteps // every, M, 2)."""
    x, y = r0[:, 0].copy(), r0[:, 1].copy()
    sd, out = np.sqrt(2 * dt / beta), []
    for n in range(nsteps):
        fx, fy = force(x, y, a, c, lam)
        x = x + fx * dt + sd * rng.standard_normal(len(x))
        y = y + fy * dt + sd * rng.standard_normal(len(y))
        if (n + 1) % every == 0:
            out.append(np.stack([x, y], 1))
    return np.array(out)


# ------------------------------------------------------------------ reweighting
def _estimate(logw, inB, beta):
    m = logw.max()
    w = np.exp(logw - m)
    return m + np.log(w.mean()), -np.log(w[inB].sum() / w[~inB].sum()) / beta


def independence_metropolis(logw, rng):
    """Metropolis chain over i.i.d. proposals with log weights logw, accepting with min(1, w'/w).
    Returns the index of the state at each step and the acceptance rate."""
    logu, cur, acc = np.log(rng.random(len(logw))), 0, 0
    idx = np.empty(len(logw), dtype=int)
    for i in range(len(logw)):
        if logu[i] < logw[i] - logw[cur]:
            cur, acc = i, acc + 1
        idx[i] = cur
    return idx, acc / len(logw)


def estimates(logw, inB, beta=1.0, nbatch=20):
    """ln Z, Delta F = F_B - F_A and the ESS fraction from log weights, with batch-mean errors."""
    lnZ, dF = _estimate(logw, inB, beta)
    parts = [_estimate(lw, b, beta) for lw, b in zip(np.array_split(logw, nbatch), np.array_split(inB, nbatch))]
    err = np.std(parts, axis=0, ddof=1) / np.sqrt(nbatch)
    w = np.exp(logw - logw.max())
    return dict(lnZ=lnZ, lnZ_err=err[0], dF=dF, dF_err=err[1], ess=w.sum()**2 / (w**2).sum() / len(w))
