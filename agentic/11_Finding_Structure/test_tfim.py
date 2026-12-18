import numpy as np
from sklearn.decomposition import PCA

import tfim


def test_ground_state_energy_matches_free_fermions():
    for L, h in [(6, 0.3), (8, 0.5), (10, 1.5), (12, 1.0), (12, 0.05), (14, 1.0), (14, 0.1)]:
        E, _ = tfim.ground_state(L, h)
        assert abs(E - tfim.free_fermion_energy(L, h)) < 1e-10
    assert abs(tfim.free_fermion_energy(12, 1.0) - (-2 / np.sin(np.pi / 24))) < 1e-12
    assert abs(tfim.free_fermion_energy(12, 1.0) - (-15.3225951511)) < 1e-9
    assert abs(tfim.free_fermion_energy(8, 0.5) - (-8.5090822351)) < 1e-9


def test_parity_projection_fixes_the_trap():
    _, raw = tfim.ground_state(12, 0.05, project=False)
    assert tfim.parity(raw) < 0.9                       # the solver's symmetry-broken mix
    E, psi = tfim.ground_state(12, 0.05)
    assert abs(tfim.parity(psi) - 1) < 1e-12
    assert abs(E - tfim.free_fermion_energy(12, 0.05)) < 1e-10


def test_pca_of_exact_covariance_is_the_structure_factor():
    for h in [0.5, 1.0, 2.0]:
        _, psi = tfim.ground_state(12, h)
        p = tfim.probs(psi)
        lam, _ = tfim.pca_cov(tfim.exact_cov(p))
        _, S = tfim.structure_factor(tfim.correlator(p))
        assert np.abs(lam - np.sort(S)[::-1]).max() < 1e-12
        assert abs(S[0] - 12 * tfim.exact_moments(p)[0]) < 1e-12      # S(0) = L <m^2>


def test_evr1_matches_sklearn():
    _, psi = tfim.ground_state(10, 1.0)
    X = tfim.snapshots(psi, 3000, np.random.default_rng(0))
    lam, V, _ = tfim.pca(X)
    sk = PCA().fit(X)
    assert abs(lam[0] / lam.sum() - sk.explained_variance_ratio_[0]) < 1e-12
    assert abs(abs(V[:, 0] @ sk.components_[0]) - 1) < 1e-10


def test_readout_noise_scales_off_diagonal_covariance():
    p = tfim.probs(tfim.ground_state(10, 0.8)[1])
    eps = 0.03
    C, Cn = tfim.exact_cov(p), tfim.exact_cov(tfim.readout_noise(p, eps))
    off = ~np.eye(10, dtype=bool)
    assert abs(tfim.readout_noise(p, eps).sum() - 1) < 1e-12
    assert np.abs(np.diag(Cn) - 1).max() < 1e-12
    assert np.abs(Cn[off] - (1 - 2 * eps)**2 * C[off]).max() < 1e-12


def test_x_basis_magnetization_matches_hellmann_feynman():
    for h in [0.5, 1.0, 2.0]:
        psi_x = tfim.x_basis(tfim.ground_state(12, h)[1])
        assert abs(np.linalg.norm(psi_x) - 1) < 1e-12
        mx = tfim.probs(psi_x) @ tfim.magnetization(12)
        assert abs(mx - tfim.free_fermion_x(12, h)) < 1e-10
