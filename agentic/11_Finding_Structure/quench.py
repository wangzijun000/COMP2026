"""Sudden quenches of the transverse-field Ising chain, H = -sum Z_i Z_{i+1} - h sum X_i (J = 1, periodic).

Prepare a state at h0, evolve exactly with H(h1), and compare with the free-fermion closed form of the
Loschmidt echo. Snapshots are drawn with `tfim.snapshots`, as in the seed.
"""
import numpy as np
from scipy.integrate import quad
from scipy.sparse.linalg import expm_multiply

import tfim


# ------------------------------------------------------------------ states and exact evolution
def cat(L):
    """(|up...up> + |down...down>)/sqrt 2. Basis state 0 is all up (s = +1), 2^L - 1 is all down."""
    psi = np.zeros(2**L, dtype=complex)
    psi[0] = psi[-1] = 1 / np.sqrt(2)
    return psi


def initial_state(L, h0):
    """The cat state at h0 = 0, built directly; otherwise the parity-projected ground state from the seed."""
    if h0 == 0:
        return cat(L)
    return tfim.ground_state(L, h0)[1].astype(complex)


def evolve(psi0, L, h1, t_max, n_t):
    """psi(t) = exp(-i H(h1) t) psi0 on the uniform grid t = linspace(0, t_max, n_t). Returns (n_t, 2^L)."""
    H = tfim.hamiltonian(L, h1).astype(complex)
    return expm_multiply(-1j * H, psi0, start=0.0, stop=t_max, num=n_t, endpoint=True)


def polarized(psi_t):
    """P(all up) + P(all down) for each row of psi_t."""
    return np.abs(psi_t[..., 0])**2 + np.abs(psi_t[..., -1])**2


def echo(psi0, psi_t):
    """Loschmidt echo |<psi0|psi(t)>|^2 for each row of psi_t."""
    return np.abs(psi_t @ psi0.conj())**2


def correlator_t(p_t):
    """G(r, t) = <Z_0 Z_r>, averaged over the L starting sites, for each row of p_t (n_t, 2^L)."""
    L = p_t.shape[1].bit_length() - 1
    s = tfim.spins(L).astype(float)
    ZZ = np.stack([(s * np.roll(s, -r, axis=1)).mean(1) for r in range(L)], 1)    # (2^L, L)
    return p_t @ ZZ


def polarized_count(X):
    """Number of fully polarized shots (all +1 or all -1) in a snapshot array."""
    return int((np.abs(X.sum(1)) == X.shape[1]).sum())


# ------------------------------------------------------------------ free fermions
def momenta(L, bc='NS'):
    """Positive momenta: antiperiodic (2n+1) pi / L (even parity sector), or periodic 2 pi n / L without 0 and pi."""
    if bc == 'NS':
        return (2 * np.arange(L // 2) + 1) * np.pi / L
    return 2 * np.pi * np.arange(1, L // 2) / L


def eps(k, h):
    """Single-particle energy 2 sqrt(1 + h^2 - 2 h cos k), so that E0 = -(1/2) sum_k eps_k."""
    return 2 * np.sqrt(1 + h**2 - 2 * h * np.cos(k))


def sin2dtheta(k, h0, h1):
    """sin(2 Delta theta_k): the cross product of (h0 - cos k, sin k) and (h1 - cos k, sin k), normalized."""
    return (h1 - h0) * np.sin(k) / np.sqrt((1 + h0**2 - 2 * h0 * np.cos(k)) * (1 + h1**2 - 2 * h1 * np.cos(k)))


def kstar(h0, h1):
    """Momentum where Delta theta = pi/4: cos k* = (1 + h0 h1)/(h0 + h1). None if the quench does not cross h_c."""
    c = (1 + h0 * h1) / (h0 + h1)
    return np.arccos(c) if abs(c) <= 1 else None


def tstar(h0, h1, n):
    """Cusp times (2n+1) pi / (2 eps_{k*})."""
    return (2 * np.asarray(n) + 1) * np.pi / (2 * eps(kstar(h0, h1), h1))


def cos2dtheta(k, h0, h1):
    """cos(2 Delta theta_k): the dot product of (h0 - cos k, sin k) and (h1 - cos k, sin k), normalized."""
    return (1 + h0 * h1 - (h0 + h1) * np.cos(k)) / np.sqrt((1 + h0**2 - 2 * h0 * np.cos(k)) * (1 + h1**2 - 2 * h1 * np.cos(k)))


def log_factor(k, t, h0, h1):
    """-ln[1 - sin^2(2 Delta theta_k) sin^2(eps_k t)] for arrays k (last axis) and t (first axis).

    Evaluated as -ln[cos^2(2 dtheta) + sin^2(2 dtheta) cos^2(eps t)], a sum of two non-negative terms, so that
    rounding cannot push the argument below zero next to k* (it did at t*_1 in the first build, giving NaN).
    """
    k, t = np.asarray(k, float), np.asarray(t, float)
    c2, s2 = cos2dtheta(k, h0, h1)**2, sin2dtheta(k, h0, h1)**2
    return -np.log(c2 + s2 * np.cos(np.multiply.outer(t, eps(k, h1)))**2)


def rate_L(L, t, h0, h1, bc='NS'):
    """Finite-L rate function lambda_L(t) = -(1/L) ln(echo), from the closed form."""
    return log_factor(momenta(L, bc), t, h0, h1).sum(-1) / L


def echo_L(L, t, h0, h1, bc='NS'):
    return np.exp(-L * rate_L(L, t, h0, h1, bc))


def rate_inf(t, h0, h1, epsabs=1e-13):
    """lambda_inf(t) = (1/2 pi) int_0^pi -ln[...] dk by adaptive quadrature, splitting at k* if it exists."""
    ks = kstar(h0, h1)
    pts = [ks] if ks is not None else None
    out = []
    for tt in np.atleast_1d(t):
        val, _ = quad(lambda k: log_factor(k, tt, h0, h1), 0, np.pi, points=pts, limit=400,
                      epsabs=epsabs, epsrel=1e-12)
        out.append(val / (2 * np.pi))
    return np.array(out) if np.ndim(t) else out[0]


def rate_dephased(h0, h1):
    """t -> infinity limit: the phase eps_k t averages out, <-ln(1 - a sin^2 phi)> = -2 ln[(1 + sqrt(1-a))/2]."""
    f = lambda k: -2 * np.log((1 + np.sqrt(1 - sin2dtheta(k, h0, h1)**2)) / 2)
    ks = kstar(h0, h1)
    return quad(f, 0, np.pi, points=[ks] if ks is not None else None, limit=400)[0] / (2 * np.pi)


def one_sided_slopes(t0, h0, h1, d=1e-4):
    """Left and right derivatives of lambda_inf at t0, second-order one-sided differences with step d."""
    f = rate_inf(np.array([t0 - 2 * d, t0 - d, t0, t0 + d, t0 + 2 * d]), h0, h1)
    left = (3 * f[2] - 4 * f[1] + f[0]) / (2 * d)
    right = (-3 * f[2] + 4 * f[3] - f[4]) / (2 * d)
    return left, right


def kink_jump(h0, h1, n):
    """Slope jump of lambda_inf at t*_n from the local expansion A dk^2 + (B dk + C tau)^2:  -2 C sqrt(A) / (A + B^2)."""
    k = kstar(h0, h1)
    e = eps(k, h1)
    A = 4 * h1**2 * np.sin(k)**2 / e**2 if h0 == 0 else None
    if A is None:          # general h0: numerical second derivative of 1 - sin^2(2 dtheta) at k*
        dk = 1e-5
        g = lambda q: 1 - sin2dtheta(q, h0, h1)**2
        A = (g(k + dk) - 2 * g(k) + g(k - dk)) / (2 * dk**2)
    B = 2 * h1 * np.sin(k) / (e / 2) * tstar(h0, h1, n)       # d eps / dk at k*, times t*_n
    C = e
    return -2 * C * np.sqrt(A) / (A + B**2)
