"""Extension of the Boltzmann-generator session: defensive components adapted to the flow.

Latent mixtures: z ~ (1 - eps) N(0, I) + eps * comp, r = f(z), with comp a wider Gaussian N(0, tau^2 I) or a
multivariate Student-t. Their density is exact and needs no inverse pass:
    log q(r) = log[(1 - eps) N(z) + eps comp(z)] - log|det df/dz|.
Also: reproduction of the seed's trained flows (cached), the tail slopes of a flow, the Pareto k-hat diagnostic,
and the dimension study (cached). Plan and predictions: Extension_Plan.md.
"""
import copy
import math
from pathlib import Path

import numpy as np
import torch

import bg
import flows

torch.set_default_dtype(torch.float64)
torch.set_num_threads(3)
HERE = Path(__file__).parent
CACHE = HERE / 'ext_results'
EPS = 0.05
SEEDS = range(100, 110)  # the seed notebook's z-score seeds
N_SAMPLES = 200_000


# ------------------------------------------------------------------ latent components
class LatentGauss:
    """N(0, tau^2 I) in latent space."""

    def __init__(self, tau):
        self.tau, self.name = tau, f'latent tau={tau:g}'

    def draw(self, n, d):
        return self.tau * torch.randn(n, d)

    def logpdf(self, z):
        return flows.log_normal(z, self.tau)


class LatentT:
    """Multivariate Student-t with nu degrees of freedom and unit scale: z = g * sqrt(nu / chi2_nu)."""

    def __init__(self, nu):
        self.nu, self.name = nu, f'latent t, nu={nu:g}'

    def draw(self, n, d):
        g = torch.randn(n, d)
        c = torch.distributions.Chi2(torch.tensor(float(self.nu))).sample((n,))
        return g * torch.sqrt(self.nu / c)[:, None]

    def logpdf(self, z):
        d, nu = z.shape[1], self.nu
        return (math.lgamma((nu + d) / 2) - math.lgamma(nu / 2) - 0.5 * d * math.log(nu * math.pi)
                - 0.5 * (nu + d) * torch.log1p((z**2).sum(1) / nu))


def latent_mix_logpdf(z, comp, eps=EPS):
    """log of (1 - eps) N(z; 0, I) + eps comp(z)."""
    return torch.logaddexp(math.log(1 - eps) + flows.log_normal(z), math.log(eps) + comp.logpdf(z))


class SampleGauss:
    """Follow-up: a Gaussian in configuration space adapted to the flow's samples, N(mu, s^2 diag(sd^2)), with mu and
    sd the mean and standard deviations of n pure-flow samples (seed 99, separate from the test seeds)."""

    def __init__(self, flow, s=2.0, n=100_000, seed=99):
        with torch.no_grad():
            torch.manual_seed(seed)
            r, _ = flow.sample(n)
        self.mu, self.sd, self.s = r.mean(0), r.std(0), s
        self.name = f'adapted Gaussian, s={s:g}'

    def draw(self, n, d):
        return self.mu + self.s * self.sd * torch.randn(n, d)

    def logpdf(self, r):
        u = (r - self.mu) / (self.s * self.sd)
        return flows.log_normal(u) - torch.log(self.s * self.sd).sum()


@torch.no_grad()
def reweight_rspace(flow, n, comp, eps=EPS, beta=1.0, seed=1):
    """Like flows.reweight with the broad Gaussian replaced by comp (same random stream: the broad component's
    Gaussian draws come in the same order)."""
    torch.manual_seed(seed)
    r, _ = flow.sample(n)
    broad = torch.rand(n) < eps
    r[broad] = comp.draw(int(broad.sum()), flow.dim)
    lq = torch.logaddexp(math.log(1 - eps) + flow.log_q(r), math.log(eps) + comp.logpdf(r))
    return r.numpy(), (-beta * bg.energy(r) - lq).numpy()


@torch.no_grad()
def reweight_latent(flow, n, comp, eps=EPS, beta=1.0, seed=1, return_z=False):
    """n samples from the latent mixture pushed through the flow, and their log weights.
    The random stream matches flows.reweight: the same z for the flow part, the same mask, and the broad
    component's Gaussian draws in the same order."""
    torch.manual_seed(seed)
    z = torch.randn(n, flow.dim)
    broad = torch.rand(n) < eps
    z[broad] = comp.draw(int(broad.sum()), flow.dim)
    r, ld = flow(z)
    lq = latent_mix_logpdf(z, comp, eps) - ld
    out = (r.numpy(), (-beta * bg.energy(r) - lq).numpy())
    return out + ((z, lq),) if return_z else out


@torch.no_grad()
def inverse_on(flow, R, chunk=200_000):
    """z = f^{-1}(r) and log|det dz/dr| at many points, in chunks."""
    zs, lds = [], []
    for i in range(0, len(R), chunk):
        z, ld = flow.inverse(R[i:i + chunk])
        zs.append(z)
        lds.append(ld)
    return torch.cat(zs), torch.cat(lds)


@torch.no_grad()
def log_q_samplers(flow, R, samplers, eps=EPS, sigma0=2.0):
    """log q of each sampler at the points R (torch, shape (N, d)), from one inverse pass.
    samplers: dict name -> None (pure flow), 'fixed' (seed mixture) or a latent component."""
    z, ld = inverse_on(flow, R)
    lq_f = flows.log_normal(z) + ld
    out = {}
    for name, s in samplers.items():
        if s is None:
            lq = lq_f
        elif isinstance(s, str) and s == 'fixed':
            lq = torch.logaddexp(math.log(1 - eps) + lq_f, math.log(eps) + flows.log_normal(R, sigma0))
        elif isinstance(s, SampleGauss):
            lq = torch.logaddexp(math.log(1 - eps) + lq_f, math.log(eps) + s.logpdf(R))
        else:
            lq = latent_mix_logpdf(z, s, eps) + ld
        out[name] = lq.numpy()
    return out


def log_int_p2q(lp, lq, dA, mask=None):
    """log of the grid integral of p^2/q (log-sum-exp, so infinite-variance flows do not overflow)."""
    a = 2 * lp - lq
    if mask is not None:
        a = a[mask]
    m = a.max()
    return m + np.log(np.exp(a - m).sum() * dA)


# ------------------------------------------------------------------ tails of a flow
@torch.no_grad()
def tail_slopes(flow, xs, ys=(50.0, 100.0)):
    """|f^{-1}(x, y)| / |y| on vertical rays (other components 0), for y = +-ys. Returns array (len(ys), 2, len(xs)):
    axis 1 is the sign of y."""
    out = np.empty((len(ys), 2, len(xs)))
    for i, y in enumerate(ys):
        for j, sgn in enumerate((1, -1)):
            R = torch.zeros(len(xs), flow.dim)
            R[:, 0] = torch.tensor(xs)
            R[:, 1] = sgn * y
            z, _ = flow.inverse(R)
            out[i, j] = (z.norm(dim=1) / y).numpy()
    return out


def tau_c_from_slopes(xs, slope):
    """Threshold tau_c = max over rays of sqrt(g / 2 kappa), with g = slope^2 and kappa(x) = exp(-lam tanh x)."""
    kappa = np.exp(-bg.LAM * np.tanh(xs))
    return np.sqrt(slope**2 / (2 * kappa)).max()


@torch.no_grad()
def probe_tau_c(flow, R_far=100.0):
    """Lower bound on tau_c of a flow in any d: y rays at x in [-2.2, 2.2], and each solvent axis at x = +-1.
    Returns (tau_c over y rays, tau_c over solvent axes or nan)."""
    xs = np.linspace(-2.2, 2.2, 45)
    ty = tau_c_from_slopes(xs, tail_slopes(flow, xs, ys=(R_far,))[0].max(0))
    d = flow.dim
    if d <= 2:
        return ty, np.nan
    k = bg.solvent_k(d - 2)
    best = 0.0
    for x0 in (-1.0, 1.0):
        for sgn in (1, -1):
            R = torch.zeros(d - 2, d)
            R[:, 0] = x0
            R[torch.arange(d - 2), 2 + torch.arange(d - 2)] = sgn * R_far
            z, _ = flow.inverse(R)
            g = (z.norm(dim=1) / R_far).numpy()**2
            best = max(best, np.sqrt(g / (2 * k)).max())
    return ty, best


# ------------------------------------------------------------------ Pareto tail index (PSIS k-hat)
def gpd_fit(x, prior_k=10):
    """Zhang & Stephens (2009) fit of a generalized Pareto distribution to exceedances x >= 0 (sorted ascending),
    with the weak prior on k used in PSIS (Vehtari et al.). Returns the shape k (k > 0: heavy tail) and scale."""
    n = len(x)
    m = 30 + int(np.sqrt(n))
    b = 1 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))
    b = b / (3 * x[int(n / 4 + 0.5) - 1]) + 1 / x[-1]
    k = np.log1p(-b[:, None] * x).mean(1)
    L = n * (np.log(-b / k) - k - 1)
    with np.errstate(over="ignore"):
        w = 1 / np.exp(L[None, :] - L[:, None]).sum(1)
    keep = w >= 10 * np.finfo(float).eps
    w, b = w[keep] / w[keep].sum(), b[keep]
    bpost = (b * w).sum()
    kpost = np.log1p(-bpost * x).mean()
    sigma = -kpost / bpost
    kpost = (n * kpost + prior_k * 0.5) / (n + prior_k)
    return kpost, sigma


def khat(logw):
    """PSIS k-hat of importance weights from their logs: GPD shape fitted to the M = 3 sqrt(n) largest weights."""
    n = len(logw)
    M = int(min(0.2 * n, 3 * np.sqrt(n)))
    top = np.sort(logw)[-(M + 1):]
    w = np.exp(top - top[-1])
    x = w[1:] - w[0]
    return gpd_fit(x)[0]


# ------------------------------------------------------------------ the seed's flows, reproduced
def seed_data():
    """The seed notebook's training data (Step 4): 500 Langevin walkers per well, burned in, every 20 steps."""
    rng = np.random.default_rng(6)
    r0 = np.r_[np.tile([-1.0, 0.0], (500, 1)), np.tile([1.0, 0.0], (500, 1))]
    return torch.tensor(bg.langevin(r0, 12_000, 1e-3, rng)[100:].reshape(-1, 2))


def train_seed_flow(d, data):
    """The seed's recipe at dimension d, including the torch RNG state at the moment each flow was created."""
    if d == 2:
        torch.manual_seed(1)  # Step 3 ends with flows.reweight(f_kl, 200_000), seed 1, then Step 4 creates f_ml
        torch.randn(200_000, 2)
        f_ml = flows.Flow()
        flows.train(f_ml, 2000, data=data, w_ml=1.0, seed=1)
        f = copy.deepcopy(f_ml)
        flows.train(f, 1500, w_kl=1.0, seed=3)
        return f
    torch.manual_seed(10 + d)
    k = torch.tensor(bg.solvent_k(d - 2))
    data_d = torch.cat([data, torch.randn(len(data), d - 2) / k.sqrt()], 1)
    f = flows.Flow(dim=d)
    flows.train(f, 2000, data=data_d, w_ml=1.0, seed=1)
    flows.train(f, 1500, w_kl=1.0, seed=3)
    return f


def get_flows(dims, verbose=True):
    """Trained flows for each d, from ext_results/flow_d{d}.pt if present, else trained and cached."""
    import time
    CACHE.mkdir(exist_ok=True)
    out, data = {}, None
    for d in dims:
        path = CACHE / f'flow_d{d}.pt'
        f = flows.Flow(dim=d)
        if path.exists():
            f.load_state_dict(torch.load(path))
        else:
            if data is None:
                data = seed_data()
            t0 = time.time()
            f = train_seed_flow(d, data)
            torch.save(f.state_dict(), path)
            if verbose:
                print(f'trained d = {d}: {time.time() - t0:.0f} s')
        out[d] = f.eval()
    return out


# ------------------------------------------------------------------ the dimension study
def samplers():
    return {'pure flow': None, 'fixed Gaussian': 'fixed', 'latent tau=2': LatentGauss(2.0),
            'latent tau=4': LatentGauss(4.0), 'latent t5': LatentT(5)}


def one_run(flow, sampler, seed, n=N_SAMPLES):
    if sampler is None:
        return flows.reweight(flow, n, eps=0.0, seed=seed)
    if isinstance(sampler, str) and sampler == 'fixed':
        return flows.reweight(flow, n, eps=EPS, seed=seed)
    if isinstance(sampler, SampleGauss):
        return reweight_rspace(flow, n, sampler, seed=seed)
    return reweight_latent(flow, n, sampler, seed=seed)


def study_rows(flow, sampler, d, seeds=SEEDS, n=N_SAMPLES):
    """Rows per seed: z(ln Z), z(dF), sample ESS, dF error, ln Z error, k-hat, ln Z - exact."""
    ex = bg.exact(dim=d)
    rows = []
    for s in seeds:
        r, lw = one_run(flow, sampler, s, n)
        e = bg.estimates(lw, r[:, 0] > 0)
        rows.append([(e['lnZ'] - ex['lnZ']) / e['lnZ_err'], (e['dF'] - ex['dF']) / e['dF_err'], e['ess'],
                     e['dF_err'], e['lnZ_err'], khat(lw), e['lnZ'] - ex['lnZ']])
    return np.array(rows)


COLS = ['z_lnZ', 'z_dF', 'ess', 'dF_err', 'lnZ_err', 'khat', 'dlnZ']


def get_study(dims, fl, verbose=True):
    """Dimension study for every sampler, from ext_results/study_d{d}.npz if present, else computed and cached."""
    import time
    out = {}
    for d in dims:
        path = CACHE / f'study_d{d}.npz'
        if path.exists():
            z = np.load(path)
            out[d] = {k: z[k] for k in z.files}
            continue
        t0 = time.time()
        out[d] = {name: study_rows(fl[d], s, d) for name, s in samplers().items()}
        np.savez(path, **out[d])
        if verbose:
            print(f'study d = {d}: {time.time() - t0:.0f} s')
    return out


def get_followup(dims, fl, verbose=True):
    """Follow-up study of the sample-adapted Gaussian, cached separately in ext_results/followup_d{d}.npz."""
    import time
    out = {}
    for d in dims:
        path = CACHE / f'followup_d{d}.npz'
        if path.exists():
            out[d] = np.load(path)['adapted']
            continue
        t0 = time.time()
        out[d] = study_rows(fl[d], SampleGauss(fl[d]), d)
        np.savez(path, adapted=out[d])
        if verbose:
            print(f'follow-up d = {d}: {time.time() - t0:.0f} s')
    return out
