"""Transverse-field Ising chain with periodic boundaries,

    H = -J sum_i Z_i Z_{i+1} + kappa sum_i Z_i Z_{i+2} - h sum_i X_i .

Basis state b (an integer): bit i of b is site i, and s_i = 1 - 2 bit_i.
Everything here is exact, computed from psi, except `snapshots`, which samples
|psi|^2 the way an experiment does.
"""
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh


# ------------------------------------------------------------------ basis and Hamiltonian
@lru_cache(maxsize=None)
def spins(L):
    """(2^L, L) int8 array, row b holds s_i = +-1 for basis state b."""
    b = np.arange(2**L)
    s = (1 - 2 * ((b[:, None] >> np.arange(L)) & 1)).astype(np.int8)
    s.flags.writeable = False
    return s


@lru_cache(maxsize=None)
def _parts(L, J, kappa):
    """Diagonal ZZ part and sum_i X_i, built with a loop over sites only."""
    s = spins(L).astype(float)
    diag = -J * (s * np.roll(s, -1, axis=1)).sum(1) + kappa * (s * np.roll(s, -2, axis=1)).sum(1)
    b = np.arange(2**L)
    rows = np.tile(b, L)
    cols = np.concatenate([b ^ (1 << i) for i in range(L)])      # X_i flips bit i
    X = sp.csr_matrix((np.ones(L * 2**L), (rows, cols)), shape=(2**L, 2**L))
    return sp.diags(diag).tocsr(), X


def hamiltonian(L, h, J=1.0, kappa=0.0):
    Hzz, X = _parts(L, float(J), float(kappa))
    return Hzz - h * X


def parity(psi):
    """<P> with P = prod_i X_i. P flips every bit, b -> 2^L - 1 - b, so P psi = psi[::-1]."""
    return psi @ psi[::-1] / (psi @ psi)


def ground_state(L, h, J=1.0, kappa=0.0, project=True, seed=0):
    """(E0, psi) from eigsh. With project=True psi is projected onto the even-parity sector.

    The start vector is seeded so that the result, including the parity trap, is reproducible.
    """
    H = hamiltonian(L, h, J, kappa)
    v0 = np.random.default_rng(seed).standard_normal(2**L)
    _, v = eigsh(H, k=1, which='SA', v0=v0)
    psi = v[:, 0]
    if project:
        psi = psi + psi[::-1]
        norm = np.linalg.norm(psi)
        if norm < 1e-3:
            raise RuntimeError(f'eigsh returned an (almost) odd state at L={L}, h={h}')
        psi = psi / norm
    psi = psi * np.sign(psi.sum())          # stoquastic H: the ground state is positive
    return psi @ (H @ psi), psi


def free_fermion_energy(L, h):
    """Exact E0 (J = 1, even sector): -sum_n sqrt(1 + h^2 - 2h cos k_n), k_n = (2n+1) pi / L."""
    k = (2 * np.arange(L) + 1) * np.pi / L
    return -np.sqrt(1 + h**2 - 2 * h * np.cos(k)).sum()


def free_fermion_x(L, h):
    """<X_i> by Hellmann-Feynman, -(1/L) dE0/dh = (1/L) sum_n (h - cos k_n) / sqrt(1 + h^2 - 2h cos k_n)."""
    k = (2 * np.arange(L) + 1) * np.pi / L
    return ((h - np.cos(k)) / np.sqrt(1 + h**2 - 2 * h * np.cos(k))).mean()


# ------------------------------------------------------------------ snapshots
def probs(psi):
    p = np.abs(psi)**2
    return p / p.sum()


def snapshots(psi, M, rng):
    """M projective z-basis measurements of every spin: an (M, L) int8 array of +-1."""
    L = len(psi).bit_length() - 1
    idx = rng.choice(len(psi), size=M, p=probs(psi))
    return spins(L)[idx]


def flip_bits(X, eps, rng):
    """Readout error on snapshots: each bit is misread independently with probability eps."""
    return np.where(rng.random(X.shape) < eps, -X, X).astype(np.int8)


# ------------------------------------------------------------------ one 2x2 matrix on every site
def _each_site(v, U):
    """Apply the same 2x2 matrix U to every site of a length-2^L vector (reshape to [2]^L)."""
    L = len(v).bit_length() - 1
    t = v.reshape([2] * L)
    for ax in range(L):
        t = np.moveaxis(np.tensordot(U, t, axes=([1], [ax])), 0, ax)
    return t.reshape(-1)


def readout_noise(p, eps):
    """Exact distribution of bit strings after each bit is misread with probability eps."""
    return _each_site(p, np.array([[1 - eps, eps], [eps, 1 - eps]]))


def readout_kernel(L, eps):
    """K[n', n]: probability that a string with n up spins is read with n' up spins.

    Acts on histograms of m = (2n - L) / L. Up spins read as up ~ Binom(n, 1-eps), down
    spins read as up ~ Binom(L-n, eps); n' is their sum.
    """
    from scipy.stats import binom
    K = np.zeros((L + 1, L + 1))
    for n in range(L + 1):
        K[:, n] = np.convolve(binom.pmf(np.arange(n + 1), n, 1 - eps),
                              binom.pmf(np.arange(L - n + 1), L - n, eps))
    return K


def x_basis(psi):
    """Amplitudes for measuring every spin in x: H^{(x)L} psi. Bit 0 is |+>, so s^x = 1 - 2 bit as before."""
    return _each_site(psi, np.array([[1, 1], [1, -1]]) / np.sqrt(2))


# ------------------------------------------------------------------ exact counterparts
# These take a probability vector p over basis states, so they work for any
# distribution of bit strings (noisy readout, other measurement bases, ...).
def magnetization(L):
    """m = (1/L) sum_i s_i for every basis state."""
    return spins(L).mean(1)


def exact_moments(p):
    """(<m^2>, <m^4>) under the distribution p."""
    m = magnetization(len(p).bit_length() - 1)
    return p @ m**2, p @ m**4


def exact_cov(p):
    """Exact covariance C_ij = <s_i s_j> - <s_i><s_j> of the bit strings."""
    s = spins(len(p).bit_length() - 1).astype(float)
    mean = p @ s
    return s.T @ (p[:, None] * s) - np.outer(mean, mean)


def correlator(p):
    """G(r) = <Z_0 Z_r>, r = 0..L-1, averaged over the L starting sites."""
    s = spins(len(p).bit_length() - 1).astype(float)
    Q = s.T @ (p[:, None] * s)
    L = len(Q)
    i = np.arange(L)
    return np.array([Q[i, (i + r) % L].mean() for r in range(L)])


def structure_factor(G):
    """S(k) = sum_r e^{ikr} G(r) at k = 2 pi n / L. G(r) = G(L-r), so S is real."""
    L = len(G)
    k = 2 * np.pi * np.arange(L) / L
    return k, np.cos(np.outer(k, np.arange(L))) @ G


def binder(m2, m4):
    return 1 - m4 / (3 * m2**2)


# ------------------------------------------------------------------ PCA (plain numpy, as on the manual day)
def pca_cov(C):
    """Eigenvalues (largest first) and eigenvectors (columns) of a covariance matrix."""
    lam, V = np.linalg.eigh(C)
    return lam[::-1], V[:, ::-1]


def pca(X):
    """Center, form the covariance, diagonalize. Returns (eigenvalues, eigenvectors, projections)."""
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(0)
    lam, V = pca_cov(Xc.T @ Xc / len(X))
    return lam, V, Xc @ V
