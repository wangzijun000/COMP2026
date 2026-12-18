"""Fast checks of bg.py and flows.py. Run with: pytest -q test_bg.py"""
import numpy as np
import torch
import bg
import flows


def perturbed_flow(seed=0, scale=0.2):
    torch.manual_seed(seed)
    f = flows.Flow()
    with torch.no_grad():
        for p in f.parameters():
            p.add_(scale * torch.randn_like(p))
    return f


def test_quadrature_matches_2d_grid():
    R, X, Y, dA = bg.grid(xlim=2.5, ylim=12.0, nx=1001, ny=2401)
    lnZ2 = np.log(np.exp(-bg.energy(R).numpy()).sum() * dA)
    assert abs(lnZ2 - bg.exact()['lnZ']) < 1e-8


def test_delta_F_vanishes_at_T_star():
    assert abs(bg.exact(beta=1 / (2 * bg.C / bg.LAM))['dF']) < 1e-10


def test_solvent_modes_add_gaussian_factors():
    k = bg.solvent_k(3)
    assert np.allclose(k, [0.25, 1.0, 4.0])
    assert np.isclose(bg.exact(dim=5)['lnZ'] - bg.exact()['lnZ'], 0.5 * np.log(2 * np.pi / k).sum())
    r = torch.zeros(1, 5)
    r[0, 2:] = 1.0
    assert np.isclose(bg.energy(r).item() - bg.energy(r[:, :2]).item(), 0.5 * k.sum())


def test_independence_metropolis_samples_the_target():
    torch.manual_seed(5)
    r = 2.0 * torch.randn(400_000, 2)
    logw = (-bg.energy(r) - flows.log_normal(r, 2.0)).numpy()
    idx, acc = bg.independence_metropolis(logw, np.random.default_rng(5))
    e = bg.estimates(np.zeros(len(idx)), r[idx, 0].numpy() > 0)  # count the wells along the chain
    assert 0 < acc < 1 and abs(e['dF'] - bg.exact()['dF']) < 4 * e['dF_err']
    assert bg.independence_metropolis(np.zeros(10), np.random.default_rng(0))[1] == 1.0


def test_force_matches_autograd():
    r = torch.randn(200, 2) * torch.tensor([1.5, 3.0])
    r.requires_grad_(True)
    g = torch.autograd.grad(bg.energy(r).sum(), r)[0].numpy()
    fx, fy = bg.force(*r.detach().numpy().T)
    assert np.abs(np.c_[fx, fy] + g).max() < 1e-10


def test_flow_is_invertible_and_logdets_agree():
    f = perturbed_flow()
    z = torch.randn(1000, 2)
    r, ld_f = f(z)
    z2, ld_i = f.inverse(r)
    assert (z2 - z).abs().max() < 1e-10
    assert (ld_f + ld_i).abs().max() < 1e-10


def test_logdet_matches_autograd_jacobian():
    f = perturbed_flow(1)
    for z in torch.randn(10, 2):
        J = torch.autograd.functional.jacobian(lambda u: f(u[None])[0][0], z)
        assert abs(torch.logdet(J).item() - f(z[None])[1].item()) < 1e-10  # J has det > 0


def test_density_matches_sampling():
    """The grid integral of q over a box equals the fraction of samples that land in it.
    The perturbed flow puts about 9% of its mass outside the box, so this is not 1 - 0."""
    f = perturbed_flow(2)
    R, X, Y, dA = bg.grid(xlim=10.0, ylim=10.0, nx=1001, ny=1001)
    for eps in [0.0, 0.05]:
        mass = np.exp(flows.log_q_on(f, R, eps=eps)).sum() * dA
        r, _ = flows.reweight(f, 400_000, eps=eps)
        frac = (np.abs(r) < 10).all(1).mean()
        assert mass < 0.95 and abs(mass - frac) < 4 * np.sqrt(frac * (1 - frac) / len(r))


def test_importance_sampling_is_unbiased_for_a_broad_gaussian():
    torch.manual_seed(3)
    r = 2.0 * torch.randn(1_000_000, 2)
    logw = (-bg.energy(r) - flows.log_normal(r, 2.0)).numpy()
    e, ex = bg.estimates(logw, r[:, 0].numpy() > 0), bg.exact()
    assert abs(e['lnZ'] - ex['lnZ']) < 4 * e['lnZ_err']
    assert abs(e['dF'] - ex['dF']) < 4 * e['dF_err']


def test_langevin_equilibrates_over_a_low_barrier():
    rng = np.random.default_rng(4)
    traj = bg.langevin(np.tile([-1.0, 0.0], (400, 1)), 10_000, 1e-3, rng, a=1.0)
    pB_walker = (traj[250:, :, 0] > 0).mean(0)  # discard the first 5 time units
    err = pB_walker.std(ddof=1) / np.sqrt(len(pB_walker))
    assert abs(pB_walker.mean() - bg.exact(a=1.0)['pB']) < 4 * err + 0.005  # 0.005 covers the O(dt) bias
