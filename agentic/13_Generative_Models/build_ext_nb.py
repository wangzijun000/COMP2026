"""Write and execute BG_Extension.ipynb, the portfolio extension of the Boltzmann-generator session.

Heavy results (the seed's flows re-trained at d = 2..32, the dimension study, the follow-up study) are cached in
ext_results/ by bg_ext.py; run_ext.py fills the cache. Delete a file to recompute it.
"""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor
from pathlib import Path

HERE = Path(__file__).parent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

# ---------------------------------------------------------------- intro
md(r"""
# A Defensive Component Adapted to the Flow

*Portfolio extension of `Boltzmann_Generator.ipynb`. Plan and predictions: `Extension_Plan.md`, written before any of
this code ran; follow-up sections were added at 00:10 and 04:40, and each says what had been seen.*

The seed session found that every pure flow has infinite-variance importance weights: its Gaussian tails in $y$ are
too narrow. Drawing 5% of the samples from a fixed broad Gaussian $\mathcal N(0, 2^2 I)$ bounds the weights. In 2D that
gave an ESS of 0.937 and honest error bars. With harmonic solvent modes up to $d = 16$, $\Delta F$ stayed honest, but
the pure flow's $\ln\hat Z$ came out 1.3–2$\sigma$ low at every $d$, and the fixed mixture's ESS halved.

**The question.** Can a defensive component that is adapted to the flow keep $\ln Z$ honest in high dimension
without that ESS loss?

**The candidates.** Mix in latent space and push both parts through the same flow:
$\mathbf z \sim (1-\varepsilon)\,\mathcal N(0, I) + \varepsilon\,c(\mathbf z)$, $\mathbf r = f(\mathbf z)$. The density stays exact
and needs no inverse pass,
$$
\log q(\mathbf r) = \log\big[(1-\varepsilon)\,\mathcal N(\mathbf z; 0, I) + \varepsilon\, c(\mathbf z)\big] - \log\Big|\det\frac{\partial f}{\partial\mathbf z}\Big| .
$$

| sampler | defensive part ($\varepsilon = 0.05$) | adapted to the flow? |
|---|---|---|
| pure flow | none | |
| fixed Gaussian (seed) | $\mathcal N(\mathbf r; 0, 2^2 I)$ in configuration space | no |
| latent $\tau = 2$, latent $\tau = 4$ | $c = \mathcal N(\mathbf z; 0, \tau^2 I)$ | yes, through the map |
| latent t5 | $c$ = multivariate Student-t, $\nu = 5$, unit scale | yes, through the map |
| adapted Gaussian (follow-up, §6) | $\mathcal N(\mathbf r; \hat\mu, 2^2\,\mathrm{diag}\,\hat\sigma^2)$ from the flow's samples | yes, through its samples |
""")
code(r"""
import numpy as np, matplotlib.pyplot as plt, torch, time, math
from scipy import stats
import bg, flows, bg_ext as be

torch.set_default_dtype(torch.float64)
torch.set_num_threads(3)
C_EX, C_LV, C_KL, C_ML, C_BG = '#222222', '#8a8a85', '#eb6834', '#2a78d6', '#1baf7a'
COL = {'pure flow': C_LV, 'fixed Gaussian': C_BG, 'latent tau=2': '#86b6ef', 'latent tau=4': '#104281',
       'latent t5': C_KL, 'adapted Gaussian': '#8e44ad'}
LAB = {'pure flow': 'pure flow', 'fixed Gaussian': 'fixed Gaussian (seed)', 'latent tau=2': r'latent $\tau=2$',
       'latent tau=4': r'latent $\tau=4$', 'latent t5': r'latent $t_5$', 'adapted Gaussian': 'adapted Gaussian (follow-up)'}
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'lines.linewidth': 1.6, 'legend.frameon': False})

CHECKS = []
def check(name, ok, detail=''):
    CHECKS.append((name, bool(ok)))
    print(f"CHECK {name}: {'PASS' if ok else 'FAIL'}   {detail}")

T_START = time.time()
DIMS, PRED_DIMS = [2, 4, 8, 16, 32], [2, 4, 8, 16]
FL = be.get_flows(DIMS)            # cached state_dicts, else trained with the seed's recipe (about 2 min)
STUDY = be.get_study(DIMS, FL)     # cached, else about 4 min
FU = be.get_followup(DIMS, FL)     # cached, else about 4 min
for d in DIMS: STUDY[d]['adapted Gaussian'] = FU[d]
NAMES = ['pure flow', 'fixed Gaussian', 'latent tau=2', 'latent tau=4', 'latent t5', 'adapted Gaussian']
ex = bg.exact()
BAND = 3 / np.sqrt(10)
""")

# ---------------------------------------------------------------- 1. reproduction
md(r"""
## 1. The seed's flows, reproduced

A like-for-like comparison needs the seed's trained flows. `bg_ext.train_seed_flow` repeats the seed's recipe: the
same Langevin data, the same training calls, and the same torch random state at the moment each flow is created
(for the 2D flow that state is left behind by Step 3's last sampling call). Training is done once and cached. The
pure-flow and fixed-mixture runs below use the seed's own sampling code with the seed's ten seeds, so they should
repeat the seed's §7 table. These CHECKs are exact or to the printed precision.
""")
code(r"""
R16, X16, Y16, dA16 = bg.grid(ylim=16, ny=1601)
lp16 = (-bg.energy(R16) - ex['lnZ']).numpy()
fp = bg.grid_stats(lp16, flows.log_q_on(FL[2], R16, eps=be.EPS), X16, dA16)['int_p2q']
check('the 2D flow is the seed\'s: grid int p^2/q_mix equals 1.06730499 (rel 1e-6)', abs(fp / 1.06730499 - 1) < 1e-6,
      f'{fp:.8f}')
SEED_TABLE = {2: (0.937, 0.19, -1.64), 4: (0.856, -0.22, -1.26), 8: (0.772, -0.76, -1.87), 16: (0.480, -0.78, -2.13)}
print(f"{'d':>3} {'ESS fixed':>10} {'seed':>6} {'z(lnZ) fixed':>13} {'seed':>6} {'z(lnZ) pure':>12} {'seed':>6}")
dev = 0
for d, (e0, zm0, zp0) in SEED_TABLE.items():
    e, zm, zp = STUDY[d]['fixed Gaussian'][:, 2].mean(), STUDY[d]['fixed Gaussian'][:, 0].mean(), STUDY[d]['pure flow'][:, 0].mean()
    dev = max(dev, abs(e - e0), abs(zm - zm0) - 0.005, abs(zp - zp0) - 0.005)
    print(f'{d:>3} {e:10.3f} {e0:6.3f} {zm:+13.2f} {zm0:+6.2f} {zp:+12.2f} {zp0:+6.2f}')
check('the seed\'s Section 7 table is reproduced at d = 2..16 (ESS to 0.001, z-scores to 0.01)', dev < 0.001)
""")

# ---------------------------------------------------------------- 2. densities
md(r"""
## 2. The latent mixtures: exact densities

For a latent mixture, $\log q$ comes from the sampled $\mathbf z$ and the forward log-determinant. Evaluating the same
points through $f^{-1}$ must give the same number. The grid CHECK compares the density with the distribution the
sampler actually produces; it uses $\varepsilon = 0.5$ so that the defensive part carries real weight. The last
CHECK tests the t sampler through its radial law: $|\mathbf z|^2/d$ follows an $F(d, \nu)$ distribution. The first CHECK
is exact; the other two are Monte Carlo CHECKs.
""")
code(r"""
dev = 0
for d in (2, 16):
    for comp in (be.LatentGauss(4.0), be.LatentT(5)):
        r, lw, (z, lq) = be.reweight_latent(FL[d], 20_000, comp, seed=5, return_z=True)
        lq2 = be.log_q_samplers(FL[d], torch.tensor(r), {'c': comp})['c']
        dev = max(dev, np.abs(lq.numpy() - lq2).max())
check('latent mixtures: log q from z equals log q through f^{-1} (1e-10)', dev < 1e-10, f'max diff {dev:.1e}')

Rb, Xb, Yb, dAb = bg.grid(xlim=2.5, ylim=6.0, nx=1001, ny=1201)
ok, det = True, []
for comp in (be.LatentGauss(4.0), be.LatentT(5)):
    mass = np.exp(be.log_q_samplers(FL[2], Rb, {'c': comp}, eps=0.5)['c']).sum() * dAb
    r, _ = be.reweight_latent(FL[2], 400_000, comp, eps=0.5, seed=11)
    frac = ((np.abs(r[:, 0]) < 2.5) & (np.abs(r[:, 1]) < 6)).mean()
    err = np.sqrt(frac * (1 - frac) / len(r))
    ok &= abs(mass - frac) < 3 * err
    det.append(f'{comp.name}: grid {mass:.5f}, samples {frac:.5f} +- {err:.5f}')
check('latent mixtures (eps = 0.5): grid mass in a box equals the fraction of samples in it (MC)', ok, '; '.join(det))

torch.manual_seed(12)
u = (be.LatentT(5).draw(400_000, 16)**2).sum(1).numpy() / 16
P, P0 = (u <= 1).mean(), stats.f.cdf(1, 16, 5)
check('t sampler: P(|z|^2/d <= 1) equals the F(16, 5) value (MC)', abs(P - P0) < 3 * np.sqrt(P0 * (1 - P0) / len(u)),
      f'{P:.4f} vs {P0:.4f}')
""")

# ---------------------------------------------------------------- 3. tails
md(r"""
## 3. How wide must the latent component be? The tails of the flow

Every coupling layer has a log-scale $|s| < 2$ and a bounded shift, so the log-determinant is bounded, and along a
vertical ray at fixed $x$ the inverse map becomes linear: $|f^{-1}(x, y)| \to \sqrt{g(x)}\,|y|$. A latent Gaussian of width
$\tau$ then gives $q_\tau \sim e^{-g y^2/2\tau^2}$, while $p^2 \sim e^{-\kappa(x) y^2}$ with $\kappa = e^{-\tanh x}$.
So $\int p^2/q$ converges along the ray only if $\tau^2 > g/2\kappa$, and over the grid only if
$$
\tau > \tau_c = \max_x \sqrt{g(x)/2\kappa(x)} .
$$
A flow with the right tails ($g = \kappa$) would need only $\tau > 1/\sqrt2$. The CHECKs below measure $g$ on the 2D
flow at $|y| = 50$ to 800.
""")
code(r"""
XS = np.linspace(-2.2, 2.2, 89)
YS = (50.0, 100.0, 200.0, 400.0, 800.0)
SL = be.tail_slopes(FL[2], XS, ys=YS)          # (len(YS), sign, x)
rel = np.abs(SL[0] / SL[1] - 1)
taus_c = [be.tau_c_from_slopes(XS, SL[i].max(0)) for i in range(len(YS))]
TAU_C = taus_c[1]
kap = np.exp(-np.tanh(XS))
i_c = np.unravel_index(np.sqrt(SL[1]**2 / (2 * kap)).argmax(), SL[1].shape)
X_C = XS[i_c[1]]
print('|f^-1|/|y| at |y| = 100, every 0.4 in x:')
print('  +y:', np.round(SL[1, 0, ::8], 2)); print('  -y:', np.round(SL[1, 1, ::8], 2))
print(f'tau_c at |y| = ' + ', '.join(f'{y:g}: {t:.3f}' for y, t in zip(YS, taus_c)) + f';  set by the ray at x = {X_C:+.2f}')
check('asymptotically affine: |f^-1|/|y| changes by < 2% from |y| = 50 to 100 at every x (prediction)', rel.max() < 0.02,
      f'max change {rel.max():.3f} at x = {XS[np.unravel_index(rel.argmax(), rel.shape)[1]]:+.2f}')
check('follow-up: tau_c changes by < 1% from |y| = 50 to 800', max(taus_c) / min(taus_c) - 1 < 0.01,
      f'{min(taus_c):.3f} to {max(taus_c):.3f}')
check('tau_c of the 2D flow lies between 1.7 and 3.5 (prediction)', 1.7 < TAU_C < 3.5, f'tau_c = {TAU_C:.2f}')
""")
md(r"""
The prediction about the slope failed as written: at $x = 0.1$ the ratio still moves by 3.8% between $|y| = 50$ and 100.
The conditioners' tanh units saturate slowly when their input weights are small, so the slope keeps drifting, by
1.9% from 100 to 200 and less beyond. What matters for convergence is $\tau_c$, and that is stable to 0.4% from
$|y| = 50$ to 800. The binding ray is not in either well but near the barrier, where the flow's tail is narrowest.

The same probe works in any dimension: along $y$ at each $x$, and along each solvent axis. It only looks at some
directions, so it gives a lower bound on $\tau_c$.
""")
code(r"""
TC = {d: be.probe_tau_c(FL[d]) for d in DIMS}
print(f"{'d':>3} {'tau_c, y rays':>14} {'tau_c, solvent axes':>20}")
for d in DIMS: print(f'{d:>3} {TC[d][0]:14.2f} {TC[d][1]:20.2f}')
""")
md(r"""
Along the solvent axes the flows need only $\tau \approx 0.73$, just above the $1/\sqrt2$ of a perfect fit: the solvent
modes were learned from exact Gaussian data. Along $y$ every flow needs $\tau > 2.1$, so $\tau = 2$ is below the
threshold at every $d$ and $\tau = 4$ is above it at every $d$.
""")

# ---------------------------------------------------------------- 4. grid
md(r"""
## 4. The 2D grid test

On the grid, $\int p^2/q$ is exact for any sampler. The latent-Gaussian scan tests the threshold formula: it should
converge for $\tau > \tau_c$ and diverge below. One inverse pass over the grid gives $\mathbf z$ and the log-determinant;
every latent mixture is then a cheap function of $\mathbf z$. Sums are done in log space, so divergent integrals do not
overflow.
""")
code(r"""
t0 = time.time()
RG, XG, YG, dAG = bg.grid(ylim=24, ny=2401)        # same nodes as the seed's grids, spacing 0.02 in y
lpG = (-bg.energy(RG) - ex['lnZ']).numpy()
TAUS = [1.5, 2.0, 2.5, 3.0, 4.0, 6.0]
SAMP2 = {'pure flow': None, 'fixed Gaussian': 'fixed', 'latent t5': be.LatentT(5),
         'adapted Gaussian': be.SampleGauss(FL[2]), **{f'latent tau={t:g}': be.LatentGauss(t) for t in TAUS}}
LQG = be.log_q_samplers(FL[2], RG, SAMP2)
YLIMS = [8, 12, 16, 24]
masks = {yl: np.abs(YG.ravel()) <= yl + 1e-9 for yl in YLIMS}
LI = {k: np.array([be.log_int_p2q(lpG, LQG[k], dAG, masks[yl]) for yl in YLIMS]) for k in SAMP2}
print(f'grid of {len(RG)} points: {time.time() - t0:.0f} s\n')
print(f"{'sampler':18s}" + ''.join(f'{f"|y|<{yl}":>14s}' for yl in YLIMS) + f"{'ESS_inf':>9s}")
for k in SAMP2:
    v = LI[k] / np.log(10)
    cells = ''.join(f'{10**x:14.8f}' if x < 3 else f'{"1e%.0f" % x:>14s}' for x in v)
    print(f'{k:18s}{cells}{np.exp(-LI[k][-1]):9.4f}')
""")
code(r"""
grow = {k: LI[k][3] - LI[k][2] for k in SAMP2}     # log of the ratio |y|<24 : |y|<16
conv = lambda k: abs(np.expm1(grow[k])) < 1e-6
hi = [t for t in TAUS if t >= 1.15 * TAU_C]; lo = [t for t in TAUS if t <= 0.85 * TAU_C]
check(f'fixed Gaussian: same int p^2/q as in the seed (1.0673050) and converged', conv('fixed Gaussian')
      and abs(np.exp(LI['fixed Gaussian'][2]) - 1.06730499) < 1e-7)
check(f'threshold: every tau >= 1.15 tau_c converges (tau = {hi}) and every tau <= 0.85 tau_c grows > 10x '
      f'from |y|<16 to |y|<24 (tau = {lo}) (prediction)',
      all(conv(f'latent tau={t:g}') for t in hi) and all(grow[f'latent tau={t:g}'] > np.log(10) for t in lo),
      '; '.join(f'tau={t:g}: x{np.exp(min(grow[f"latent tau={t:g}"], 700)):.3g}' for t in TAUS))
check('tau = 2 diverges in 2D (grows > 10x from |y|<16 to |y|<24) (prediction)', grow['latent tau=2'] > np.log(10),
      f"x{np.exp(min(grow['latent tau=2'], 700)):.3g}")
e_fix, e_t = np.exp(-LI['fixed Gaussian'][-1]), np.exp(-LI['latent t5'][-1])
check('latent t5 in 2D: int p^2/q converges, and ESS_inf within 0.02 of the fixed Gaussian (prediction)',
      conv('latent t5') and abs(e_t - e_fix) < 0.02, f'ESS_inf {e_t:.4f} vs {e_fix:.4f}')
check('follow-up: adapted Gaussian in 2D: int p^2/q converges (prediction)', conv('adapted Gaussian'),
      f"ESS_inf {np.exp(-LI['adapted Gaussian'][-1]):.4f}")
""")
md(r"""
The threshold formula works. The scan diverges at $\tau = 1.5$ and 2 and converges from $\tau = 2.5$ up, on either side
of $\tau_c = 2.29$, which came from the tail slopes alone. Above the threshold the latent Gaussians are good samplers in
2D: $\mathrm{ESS}_\infty$ is 0.927 at $\tau = 2.5$ and 0.932 at $\tau = 3$, close to the fixed Gaussian's 0.937.

**One prediction failed.** The latent t converges, as it must, but its $\mathrm{ESS}_\infty$ is 0.700, not within 0.02 of
0.937. Its weights are bounded, but the bound is large. Where the flow is too thin, the t is thin too, because it goes
through the same map; it only catches up far out, where its polynomial tail wins. Section 7 shows where that happens.

The follow-up sampler of Section 8, a Gaussian fitted to the flow's samples in configuration space, gives
$\mathrm{ESS}_\infty = 0.9373$, the same as the fixed Gaussian. In 2D the seed's fixed Gaussian already has about the
right shape.
""")

# ---------------------------------------------------------------- 5. k-hat
md(r"""
## 5. A finite-variance test without a grid?

Beyond 2D there is no grid. The usual diagnostic is the Pareto $\hat k$ of PSIS (Vehtari et al.): fit a generalized
Pareto distribution to the $M = 3\sqrt n$ largest weights; $\hat k > 0.5$ means the variance is infinite. First the
estimator itself, on synthetic tails, averaged over 20 replicates of $n = 2\times10^5$ (one replicate has a standard
error of about 0.05 at $k = 0.7$). Monte Carlo CHECKs.
""")
code(r"""
rng = np.random.default_rng(13)
kp = np.mean([be.khat(np.log((rng.random(200_000)**-0.7 - 1) / 0.7)) for _ in range(20)])
ke = np.mean([be.khat(np.log(rng.exponential(size=200_000))) for _ in range(20)])
check('k-hat returns 0.7 within 0.05 for a Pareto tail with k = 0.7 (mean of 20)', abs(kp - 0.7) < 0.05, f'{kp:.3f}')
check('k-hat returns |k| < 0.05 for an exponential tail (mean of 20)', abs(ke) < 0.05, f'{ke:+.3f}')
""")

# ---------------------------------------------------------------- 6. dimension study
md(r"""
## 6. The dimension study

Each sampler, at each $d$, with the seed's ten seeds of $2\times10^5$ samples: z-scores of $\ln\hat Z$ and
$\Delta\hat F$ against the exact values, sample ESS, and $\hat k$. Honest error bars put the mean z-score of ten runs
inside $\pm 3/\sqrt{10} = \pm0.95$ (99.7%). The samplers share random numbers: the 95% of samples drawn from the flow
are the same points for every mixture of the same type. The predictions were written for $d \le 16$; $d = 32$ was
added because training there took only 36 s.
""")
code(r"""
def row(d, k):
    a = STUDY[d][k]
    return a[:, 0].mean(), a[:, 0].std(ddof=1), a[:, 1].mean(), a[:, 2].mean(), a[:, 2].min(), np.median(a[:, 5])
for d in DIMS:
    print(f'd = {d}' + ('' if d in PRED_DIMS else '   (no predictions)'))
    print(f"  {'sampler':18s} {'z(lnZ) mean':>11s} {'sd':>5s} {'z(dF) mean':>10s} {'ESS mean':>9s} {'ESS min':>8s} {'k-hat med':>9s}")
    for k in NAMES:
        zm, zs, fm, em, emin, kh = row(d, k)
        flag = '' if abs(zm) < BAND else '  <- outside +-0.95'
        print(f'  {k:18s} {zm:+11.2f} {zs:5.2f} {fm:+10.2f} {em:9.3f} {emin:8.3f} {kh:9.2f}{flag}')
""")
code(r"""
T5 = 'latent t5'
pooled = np.concatenate([STUDY[d][T5] for d in PRED_DIMS])
check('latent t5: mean z(ln Z) inside +-0.95 at every d <= 16, pooled mean inside +-0.47, pooled sd in [0.6, 1.5]; '
      'same for z(dF) (prediction)',
      all(abs(STUDY[d][T5][:, k].mean()) < BAND for d in PRED_DIMS for k in (0, 1))
      and all(abs(pooled[:, k].mean()) < 3 / np.sqrt(40) and 0.6 < pooled[:, k].std(ddof=1) < 1.5 for k in (0, 1)),
      f'z(ln Z) means ' + ', '.join(f'{STUDY[d][T5][:, 0].mean():+.2f}' for d in PRED_DIMS)
      + f'; pooled {pooled[:, 0].mean():+.2f} sd {pooled[:, 0].std(ddof=1):.2f}; z(dF) pooled {pooled[:, 1].mean():+.2f}')
check('latent t5: mean ESS >= the fixed Gaussian at every d <= 16, and by >= 0.05 at d = 16 (prediction)',
      all(STUDY[d][T5][:, 2].mean() >= STUDY[d]['fixed Gaussian'][:, 2].mean() for d in PRED_DIMS)
      and STUDY[16][T5][:, 2].mean() >= STUDY[16]['fixed Gaussian'][:, 2].mean() + 0.05,
      ', '.join(f"d={d}: {STUDY[d][T5][:, 2].mean():.3f} vs {STUDY[d]['fixed Gaussian'][:, 2].mean():.3f}" for d in PRED_DIMS))
check('latent tau=4: honest in 2D (|mean z(ln Z)| < 0.95) but mean z(ln Z) < -0.95 at d = 16 (prediction)',
      abs(STUDY[2]['latent tau=4'][:, 0].mean()) < BAND and STUDY[16]['latent tau=4'][:, 0].mean() < -BAND,
      f"{STUDY[2]['latent tau=4'][:, 0].mean():+.2f} at d=2, {STUDY[16]['latent tau=4'][:, 0].mean():+.2f} at d=16")
kh = lambda d, k: np.median(STUDY[d][k][:, 5])
check('median k-hat > 0.5 for the pure flow and < 0.5 for latent t5 at every d <= 16 (prediction)',
      all(kh(d, 'pure flow') > 0.5 and kh(d, T5) < 0.5 for d in PRED_DIMS),
      ', '.join(f"d={d}: {kh(d, 'pure flow'):.2f} / {kh(d, T5):.2f}" for d in PRED_DIMS))
""")
md(r"""
**Three of these four predictions failed, and the one that held is the negative one.**

- The latent t is not honest beyond 2D. Its mean $z(\ln Z)$ is $-1.15$, $-1.83$ and $-1.31$ at $d = 4$, 8, 16, outside the
  band, and its pooled spread is 1.74. Its ESS is below the fixed Gaussian's at $d = 2$, 4 and 8, and above it only at
  $d = 16$ (0.553 against 0.480).
- $\tau = 4$ behaves as predicted: honest in 2D (mean $-0.05$), and like the pure flow at $d = 16$ ($-1.82$ against
  $-2.13$). $\tau = 2$, below the threshold at every $d$, is outside the band from $d = 4$ on. From $d = 8$ on, no latent
  mixture protects $\ln Z$ much better than the pure flow does.
- $\hat k$ does not separate the samplers. At $d = 2$ its median is above 1 for every sampler, including $\tau = 4$,
  whose $\int p^2/q$ the grid shows to be finite. At $d = 4$ it is below 0.5 for every sampler, including the pure flow.
  It changes with the dimension, not with the sampler. The fit sees only the largest $3\sqrt n = 1342$ weights that
  $2\times10^5$ samples happen to reach, and finite variance is a statement about weights that are never sampled. The
  seed's sample ESS failed for the same reason.

At $d = 32$ every sampler fails, and now $\Delta F$ fails too (mean $z(\Delta F)$ between $+1.5$ and $+2.4$). In one seed
every sampler has an ESS of 0.002: a single flow sample, shared by all of them, carries almost all the weight.
""")

# ---------------------------------------------------------------- 7. why
md(r"""
## 7. Why adapting through the map fails

The worst run of the latent t at $d = 4$ had an ESS of 0.004. The code below finds its largest weight and draws a cut
along $y$ through it, with the other coordinates held fixed. In the figure each defensive curve includes its factor
$\varepsilon$, so where that component dominates the mixture, $\log p - \log\varepsilon c$ is the log weight $\log(w/Z)$.
""")
code(r"""
# the largest weight of the worst latent-t5 run at d = 4
d = 4
s_bad = 100 + int(STUDY[d][T5][:, 2].argmin())
r, lw, (z, lq) = be.reweight_latent(FL[d], be.N_SAMPLES, be.LatentT(5), seed=s_bad, return_z=True)
j = int(np.argmax(lw))
r_bad, z_bad = r[j], z[j].numpy()
w_share = np.exp(lw[j] - lw.max()) / np.exp(lw - lw.max()).sum()
print(f'seed {s_bad}: ESS {STUDY[d][T5][s_bad - 100, 2]:.3f}; the largest weight carries {w_share:.1%} of the total')
print(f'  at r = {np.round(r_bad, 2)}, which the flow maps to z = {np.round(z_bad, 2)} (|z| = {np.linalg.norm(z_bad):.2f})')
sd_y = np.sqrt(np.exp(np.tanh(r_bad[0])))
print(f'  y = {r_bad[1]:.2f} is {r_bad[1] / sd_y:.1f} conditional standard deviations out in well B')

# a cut along y through that point: log p and log of each sampler's defensive density
yy = np.linspace(-8, 8, 801)
Rc = torch.tensor(np.tile(r_bad, (len(yy), 1))); Rc[:, 1] = torch.tensor(yy)
lp_c = (-bg.energy(Rc) - bg.exact(dim=d)['lnZ']).numpy()
SAMP4 = {'pure flow': None, 'latent t5': be.LatentT(5), 'latent tau=4': be.LatentGauss(4.0),
         'adapted Gaussian': be.SampleGauss(FL[d])}
zc, ldc = be.inverse_on(FL[d], Rc)
cut = {'pure flow': (flows.log_normal(zc) + ldc).numpy(),
       'latent t5': (math.log(be.EPS) + be.LatentT(5).logpdf(zc) + ldc).numpy(),
       'latent tau=4': (math.log(be.EPS) + be.LatentGauss(4.0).logpdf(zc) + ldc).numpy(),
       'fixed Gaussian': (math.log(be.EPS) + flows.log_normal(Rc, 2.0)).numpy(),
       'adapted Gaussian': (math.log(be.EPS) + SAMP4['adapted Gaussian'].logpdf(Rc)).numpy()}
jb = np.argmin(np.abs(yy - r_bad[1]))
jm = np.argmax(cut['pure flow'] - lp_c)
print(f"  along the cut the flow is above p by up to {np.max(cut['pure flow'] - lp_c):.1f} (at y = {yy[jm]:.2f}); "
      f"log q_f then falls by {cut['pure flow'][jm] - cut['pure flow'][jb]:.1f} by y = {yy[jb]:.2f}")
for k, v in cut.items(): print(f'  at the bad point: log p - log({k} part) = {lp_c[jb] - v[jb]:+.1f}')
""")
code(r"""
# FIG: bg_ext_tails
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
a = ax[0]
for t in TAUS:
    g = grow[f'latent tau={t:g}'] / np.log(10)
    a.plot(t, max(g, 1e-14), 'o', color=COL['latent tau=4'] if t > TAU_C else COL['latent tau=2'], ms=7)
    a.annotate(f'$\\tau={t:g}$', (t, max(g, 1e-14)), textcoords='offset points', xytext=(6, 4), fontsize=8)
a.axvline(TAU_C, color=C_EX, ls='--', lw=1)
a.text(TAU_C, 1e-9, f'  $\\tau_c = {TAU_C:.2f}$\n  from the tail slope', fontsize=8, va='center')
a.set(yscale='log', ylim=(1e-15, 1e4), xlabel='latent width $\\tau$',
      ylabel='$\\log_{10}$ growth of $\\int p^2/q$\nfrom $|y|<16$ to $|y|<24$',
      title='2D: the slope of the flow\'s tail predicts the threshold')
a.text(4.6, 3e-14, 'converged: no growth', fontsize=7, color=C_LV, va='bottom')
a = ax[1]
a.plot(yy, lp_c, color=C_EX, lw=2, label='$\\log p$')
for k in ['pure flow', 'latent t5', 'latent tau=4', 'fixed Gaussian', 'adapted Gaussian']:
    a.plot(yy, cut[k], color=COL[k], ls='--' if k == 'pure flow' else '-',
           label=('$\\log q_f$, the flow' if k == 'pure flow' else f'$\\log \\varepsilon c$, {LAB[k]}'))
a.axvline(r_bad[1], color=C_LV, lw=0.8, ls=':')
a.annotate('largest weight\nof a $t_5$ run', (r_bad[1], lp_c[jb]), xytext=(r_bad[1] + 0.6, lp_c[jb] + 6), fontsize=8,
           arrowprops=dict(arrowstyle='->', color=C_LV, lw=0.8))
a.set(xlabel='$y$ (other coordinates fixed at that sample)', ylabel='log density', ylim=(-45, 5), xlim=(-8, 8),
      title=f'$d={d}$: a cut through the worst weight, well B')
a.legend(fontsize=7, loc='lower center', ncol=2)
plt.tight_layout(); plt.show()
""")
md(r"""
The flow's density follows $p$ up to $y \approx 3.7$, where it is slightly above $p$, and then falls by $e^{16}$ within
0.4 in $y$. At the sample, $y = 4.1$, it is $e^{14}$ below $p$. The flow maps that point to $|\mathbf z| = 5.8$, far out
in its latent tail, so every component mixed in latent space goes through the same drop. The latent t is still
$e^{8.9}$ below $p$ there, which makes this one weight about 7000 times the average; $\tau = 4$ is $e^{6.6}$ below. The
two Gaussians in configuration space never see the flow's drop. The fixed one is $e^{3.6}$ below $p$ and the adapted
one $e^{3.4}$, so a sample there would weigh at most 30 to 40 times the average.

The tail analysis of Section 3 was right about the far tails, and the grid confirmed it. At $2\times10^5$ samples,
though, the variance comes from places like this one: near the edge of $p$'s bulk, where the flow's density has a
cliff. The t's polynomial tail only helps well beyond it.

Left: the threshold test of Section 4. Right: the cut through the worst weight.
""")

# ---------------------------------------------------------------- 8. follow-up
md(r"""
## 8. Follow-up: adapt to the flow's samples, in configuration space

*Added after the study above. The plan's follow-up section, timestamped 00:10, records what I had seen when I wrote its
predictions.*

The point in Section 7 is 2.9 standard deviations from the centre of well B, close to $p$'s bulk in configuration
space. A defensive component should therefore live in configuration space, as the seed's does, but take its shape
from the flow. The simplest version is $\mathcal N(\hat\mu, s^2\,\mathrm{diag}\,\hat\sigma^2)$, with $\hat\mu$ and
$\hat\sigma^2$ the mean and variances of $10^5$ pure-flow samples (seed 99, not one of the test seeds) and $s = 2$.

Its safety does not depend on how the flow extrapolates. Its $y$ variance is about 4, above $p$'s largest conditional
variance $e^{1}$, so the weights are bounded in $y$, as for the seed's $\sigma_0 = 2$. Each solvent mode gets four times
the flow's variance instead of a fixed 4, so the stiff modes ($k = 4$, variance 1/4) are no longer 16 times too wide.
The density is exact; the flow's part needs one inverse pass, as for the fixed Gaussian. Monte Carlo CHECKs.
""")
code(r"""
AG = 'adapted Gaussian'
print(f"{'d':>3} {'z(lnZ) adapted':>15} {'fixed':>7} {'z(dF) adapted':>14} {'ESS adapted':>12} {'fixed':>7} {'pure':>7}")
for d in DIMS:
    a, f, p = STUDY[d][AG], STUDY[d]['fixed Gaussian'], STUDY[d]['pure flow']
    print(f'{d:>3} {a[:, 0].mean():+15.2f} {f[:, 0].mean():+7.2f} {a[:, 1].mean():+14.2f} {a[:, 2].mean():12.3f} '
          f'{f[:, 2].mean():7.3f} {p[:, 2].mean():7.3f}')
check('follow-up: adapted Gaussian: mean z(ln Z) and z(dF) inside +-0.95 at every d <= 16 (prediction)',
      all(abs(STUDY[d][AG][:, k].mean()) < BAND for d in PRED_DIMS for k in (0, 1)),
      'z(ln Z) ' + ', '.join(f'{STUDY[d][AG][:, 0].mean():+.2f}' for d in PRED_DIMS)
      + '; z(dF) ' + ', '.join(f'{STUDY[d][AG][:, 1].mean():+.2f}' for d in PRED_DIMS))
check('follow-up: adapted Gaussian: mean ESS >= the fixed Gaussian at every d <= 16, and by >= 0.05 at d = 16 (prediction)',
      all(STUDY[d][AG][:, 2].mean() >= STUDY[d]['fixed Gaussian'][:, 2].mean() for d in PRED_DIMS)
      and STUDY[16][AG][:, 2].mean() >= STUDY[16]['fixed Gaussian'][:, 2].mean() + 0.05,
      ', '.join(f"d={d}: {STUDY[d][AG][:, 2].mean():.3f} vs {STUDY[d]['fixed Gaussian'][:, 2].mean():.3f}" for d in PRED_DIMS))
check('follow-up: at d = 32 the adapted Gaussian is not honest either: mean z(ln Z) < -0.95 (prediction)',
      STUDY[32][AG][:, 0].mean() < -BAND, f"{STUDY[32][AG][:, 0].mean():+.2f}")
""")
code(r"""
pool = np.concatenate([STUDY[d][AG][:, 0] for d in (8, 16)])
lim = np.sqrt(stats.chi2.ppf(0.99, len(pool) - 1) / (len(pool) - 1))
check(f'follow-up: adapted Gaussian: z(ln Z) pooled over d = 8 and 16 has spread below {lim:.2f}, '
      'the 99% limit for honest error bars (20 runs)', pool.std(ddof=1) < lim,
      f'spread {pool.std(ddof=1):.2f}; largest |z| {np.abs(pool).max():.1f}')
print('\nd = 16, seed by seed (the mixtures share the pure flow\'s samples):')
print(f"{'seed':>5} {'ESS pure':>9} {'fixed':>7} {'adapted':>8}   {'z(lnZ) pure':>11} {'fixed':>6} {'adapted':>8}")
for i in range(10):
    p_, f_, a_ = (STUDY[16][k][i] for k in ('pure flow', 'fixed Gaussian', AG))
    print(f'{100 + i:>5} {p_[2]:9.3f} {f_[2]:7.3f} {a_[2]:8.3f}   {p_[0]:+11.1f} {f_[0]:+6.1f} {a_[0]:+8.1f}')
print(f"median ESS: pure {np.median(STUDY[16]['pure flow'][:, 2]):.3f}, fixed {np.median(STUDY[16]['fixed Gaussian'][:, 2]):.3f}, "
      f"adapted {np.median(STUDY[16][AG][:, 2]):.3f}")
""")
md(r"""
The adapted Gaussian keeps the mean z-score of $\ln Z$ inside the band at every $d \le 16$ ($+0.28$, $-0.34$, $-0.53$,
$-0.38$), closer to 0 than the fixed Gaussian at $d = 8$ and 16 ($-0.76$, $-0.78$), and $\Delta F$ stays honest.
**Its ESS prediction failed:** its ESS is at or above the fixed Gaussian's at every $d \le 16$, but only by up to 0.031,
short of the 0.05 I predicted at $d = 16$ (0.511 against 0.480). At $d = 32$ neither is honest.

**The error bars are better, not honest.** A mean of ten z-scores inside $\pm0.95$ is a weak test. Pooled over $d = 8$
and 16, the adapted Gaussian's z-scores have a spread of 1.53, where honest error bars give 1, and 20 honest runs would
exceed 1.38 only 1% of the time. Single runs reach $-3.2$ and $-3.5$. The follow-up CHECK above fails, and I keep it.

**The ESS "loss" is mostly not a loss.** No sampler that keeps $\ln Z$ near honest reaches the pure flow's ESS at
$d = 16$. The seed-by-seed table shows why. The mixtures share the pure flow's samples, so in a seed where a mixture's
ESS falls far below the pure flow's, one of its defensive samples has found a large weight that the flow's own samples
never reach. In seed 102 the fixed Gaussian's ESS is 0.135 against the pure flow's 0.669, and its $\ln Z$ z-score is
$+0.5$ against $-2.0$. Those large weights carry the part of $Z$ that the pure flow misses. The pure flow's ESS is higher
because it does not see them, as in 2D, where its sample ESS averaged 0.83 while the grid says its weights have
infinite variance.
""")
code(r"""
# FIG: bg_ext_dims
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
off = dict(zip(NAMES, np.linspace(-0.06, 0.06, len(NAMES))))
for k in NAMES:
    ls, mk = ('--', 's') if k == 'pure flow' else ('-', 'o')
    xd = np.array(DIMS) * np.exp(off[k])
    ess = [STUDY[d][k][:, 2].mean() for d in DIMS]
    ax[0].plot(xd, ess, mk + ls, color=COL[k], mfc='none' if k == 'pure flow' else None, ms=5, label=LAB[k])
    for j, (kk, a) in enumerate([(0, ax[1]), (1, ax[2])]):
        zz = [STUDY[d][k][:, kk] for d in DIMS]
        a.errorbar(xd, [v.mean() for v in zz], yerr=[v.std(ddof=1) / np.sqrt(len(v)) for v in zz], fmt=mk + ls,
                   color=COL[k], mfc='none' if k == 'pure flow' else None, ms=5, capsize=2, lw=1.2)
ax[0].set(ylabel='mean sample ESS fraction', ylim=(0, 1), title='ESS')
ax[0].legend(fontsize=7, loc='lower left')
for a, lab in [(ax[1], '$\\ln Z$'), (ax[2], '$\\Delta F$')]:
    a.axhspan(-BAND, BAND, color=C_LV, alpha=0.15); a.axhline(0, color=C_EX, lw=1)
    a.set(ylabel=f'mean z-score of {lab}, 10 seeds', title=f'is the error bar on {lab} honest?')
for a in ax:
    a.set(xscale='log', xticks=DIMS, xticklabels=DIMS, xlabel='dimension $d$')
    a.xaxis.set_minor_locator(plt.NullLocator())
plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------- 9. second follow-up
md(r"""
## 9. Second follow-up: other temperatures, and coverage over 100 seeds

*Added after Section 8. The plan's second follow-up, timestamped 04:40, lists what I had seen before writing its
predictions: preliminary numbers from an independent NumPy reimplementation of the sampler, run on the same trained
flow (`flow_d2.pt`, ten seeds at five temperatures), and how many of the ten seeds above fall within $\pm2\sigma$.*

**A. One flow, many temperatures.** The 2D flow was trained at $T = 1$ only. Its samples, reweighted with
$w_i(T) = e^{-E_i/T}/q(\mathbf r_i)$, that is $\log w_i(T) = \log w_i(1) + E_i\,(1 - 1/T)$, estimate $\Delta F(T)$ at any $T$.
The exact curve crosses zero at $T^* = 2c/\lambda = 2$: integrating out $y$ adds $-\tfrac T2\lambda\tanh x$ to the
effective potential, which cancels $c\tanh x$ there. Samplers: the pure flow and the seed's fixed mixture. $T = 0.5$ to
2.5 in steps of 0.1, 50 new sampling seeds (300–349) of $2\times10^5$ samples. Every $T$ reuses the same samples, so the
points of one curve are correlated. Against the broad component $\mathcal N(0, 2^2 I)$, the mixture's weights are bounded
only for $T\,e^{\lambda} \le 4$, i.e. $T \le 4/e \approx 1.47$, and have finite variance only for $T < 8/e \approx 2.94$.
Finite variance is necessary for an accurate error bar, not sufficient at a finite sample size; the coverage counts
test whether it is enough at $2\times10^5$ samples.

**B. Coverage.** Same trained flows as above, sampling seeds 100–199 (the first ten repeat the study above), four
samplers, $d = 2$ to 32. Coverage is the number of runs whose $\pm2\sigma$ interval contains the exact value. Honest error
bars give 95.4 of 100 on average, and fewer than 90 about 1% of the time, so the criterion is **at least 90**. One trained
flow per $d$: this tests the error bars of that flow, not the spread over training runs.

Both studies take about 19 minutes on 8 cores (`run_more.py`) and are cached in `ext_results/`.
""")
code(r"""
import subprocess, sys
from scipy.integrate import quad
CACHE = be.CACHE
if not all((CACHE / f).exists() for f in ['tsweep.npz'] + [f'coverage_d{d}.npz' for d in DIMS]):
    subprocess.run([sys.executable, 'run_more.py'], check=True)
TSW = np.load(CACHE / 'tsweep.npz')
TT = TSW['T']
MIX, PURE = TSW['fixed Gaussian'], TSW['pure flow']        # (seed, T, [dF, dF_err, z(dF), ESS, z(ln Z)])
EXT = np.array([bg.exact(beta=1 / t)['dF'] for t in TT])
CRIT_T, CRIT_C = 44, 90

# the exact column, against adaptive quadrature of the y-integrated weight
def z_well(t, lo, hi):
    f = lambda x: np.exp(-(bg.A * (x * x - 1)**2 + bg.C * np.tanh(x)) / t) * np.sqrt(2 * np.pi * t * np.exp(bg.LAM * np.tanh(x)))
    return quad(f, lo, hi, epsabs=0, epsrel=1e-13, limit=500)[0]
dq = max(abs(bg.exact(beta=1 / t)['dF'] + t * np.log(z_well(t, 0, 6) / z_well(t, -6, 0))) for t in (0.5, 1.0, 1.5, 2.5))
check('exact dF(T) from the quadrature grid equals scipy adaptive quadrature at T = 0.5, 1, 1.5, 2.5 (1e-9)', dq < 1e-9,
      f'max diff {dq:.1e}')
check('exact dF(T = 2) = 0 (1e-10)', abs(bg.exact(beta=0.5)['dF']) < 1e-10, f"{bg.exact(beta=0.5)['dF']:+.1e}")
i1 = int(np.argmin(abs(TT - 1)))
check("mixture: mean ESS at T = 1 equals the seed's 0.937 (0.01)", abs(MIX[:, i1, 3].mean() - 0.937) < 0.01,
      f'{MIX[:, i1, 3].mean():.4f}')

print(f"\n{'T':>4} {'exact dF':>9} | {'mixture mean +- sem':>21} {'<z>':>6} {'in 2sig':>7} {'ESS':>6} | "
      f"{'pure flow mean +- sem':>21} {'<z>':>6} {'in 2sig':>7} {'ESS':>6} {'scatter/err':>11}")
for i, t in enumerate(TT):
    line = f'{t:4.1f} {EXT[i]:+9.4f} |'
    for a in (MIX, PURE):
        m, s = a[:, i, 0].mean(), a[:, i, 0].std(ddof=1) / np.sqrt(len(a))
        line += f' {m:+10.4f} +- {s:.4f} {a[:, i, 2].mean():+6.2f} {int((abs(a[:, i, 2]) < 2).sum()):5d}/50 {a[:, i, 3].mean():6.3f} |'
    print(line + f" {PURE[:, i, 0].std(ddof=1) / PURE[:, i, 1].mean():11.2f}")
""")
code(r"""
def crossing(curve):
    j = np.where(np.diff(np.sign(curve)) != 0)[0][0]
    return TT[j] + (TT[j + 1] - TT[j]) * curve[j] / (curve[j] - curve[j + 1])
def t_star(a, nboot=2000):
    rng = np.random.default_rng(0)
    boot = [crossing(a[rng.integers(0, len(a), len(a)), :, 0].mean(0)) for _ in range(nboot)]
    return crossing(a[:, :, 0].mean(0)), np.std(boot, ddof=1)
TS_MIX, TS_PURE = t_star(MIX), t_star(PURE)
print(f'zero crossing of the seed-mean curve (bootstrap over seeds): mixture T* = {TS_MIX[0]:.4f} +- {TS_MIX[1]:.4f}, '
      f'pure flow T* = {TS_PURE[0]:.4f} +- {TS_PURE[1]:.4f}; exact 2\n')

COV_M, COV_P = (abs(MIX[:, :, 2]) < 2).sum(0), (abs(PURE[:, :, 2]) < 2).sum(0)
B50 = 3 / np.sqrt(50)
lo, hi, cold = TT <= 1.4 + 1e-9, TT >= 1.5 - 1e-9, TT <= 0.8 + 1e-9
i05, i25 = int(np.argmin(abs(TT - 0.5))), int(np.argmin(abs(TT - 2.5)))
check(f'T1 mixture, T <= 1.4: at least {CRIT_T}/50 within +-2 sigma and |<z>| < {B50:.2f} at every T (prediction)',
      (COV_M[lo] >= CRIT_T).all() and (abs(MIX[:, lo, 2].mean(0)) < B50).all(),
      f'{COV_M[lo].min()}-{COV_M[lo].max()}/50; <z> {MIX[:, lo, 2].mean(0).min():+.2f} to {MIX[:, lo, 2].mean(0).max():+.2f}')
check(f'T2 mixture: <z(dF)> > +{B50:.2f} at T = 2.5, a bias toward too high a dF (prediction)', MIX[:, i25, 2].mean() > B50,
      f'{MIX[:, i25, 2].mean():+.2f}')
check('T3 mixture: T* in [2.00, 2.05] and above 2 by more than twice its bootstrap error (prediction)',
      2.0 <= TS_MIX[0] <= 2.05 and TS_MIX[0] - 2 > 2 * TS_MIX[1], f'{TS_MIX[0]:.4f} +- {TS_MIX[1]:.4f}')
check(f'T4 pure flow: at least {CRIT_T}/50 at T = 0.5, fewer at every T >= 1.5; its ESS above the mixture at T <= 0.8 (prediction)',
      COV_P[i05] >= CRIT_T and (COV_P[hi] < CRIT_T).all() and (PURE[:, cold, 3].mean(0) > MIX[:, cold, 3].mean(0)).all(),
      f'{COV_P[i05]}/50 at T = 0.5; {COV_P[hi].min()}-{COV_P[hi].max()}/50 at T >= 1.5')
""")
code(r"""
# FIG: bg_ext_temp
Tf = np.linspace(0.45, 2.55, 85)
exf = np.array([bg.exact(beta=1 / t)['dF'] for t in Tf])
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
SW = [('fixed Gaussian', MIX, 'o', '-', 1), ('pure flow', PURE, 's', '--', -1)]
a = ax[0]
a.plot(Tf, exf, color=C_EX, lw=2, label='exact')
for k, A_, mk, ls, sg in SW:
    a.plot(TT, A_[:, :, 0].mean(0), mk, color=COL[k], mfc='none' if k == 'pure flow' else None, ms=4.5, label=LAB[k])
a.axhline(0, color=C_LV, lw=0.8); a.axvline(2, color=C_LV, lw=0.8, ls=':')
a.text(2.03, 0.9, '$T^*=2$', fontsize=8, color=C_LV)
a.set(xlabel='temperature $T$', ylabel='$\\Delta F = F_B - F_A$', title='one flow trained at $T=1$')
a.legend(fontsize=7, loc='lower left')
a = ax[1]
for k, A_, mk, ls, sg in SW:
    dev = A_[:, :, 0] - EXT
    a.errorbar(TT + 0.012 * sg, dev.mean(0), yerr=dev.std(0, ddof=1) / np.sqrt(len(dev)), fmt=mk + ls, color=COL[k],
               mfc='none' if k == 'pure flow' else None, ms=4, capsize=2, lw=1.1)
a.axhline(0, color=C_EX, lw=1)
a.set(xlabel='temperature $T$', ylabel='$\\Delta\\hat F - \\Delta F$, mean of 50 runs', title='bias')
a = ax[2]
for k, cov, mk, ls in [('fixed Gaussian', COV_M, 'o', '-'), ('pure flow', COV_P, 's', '--')]:
    a.plot(TT, cov, mk + ls, color=COL[k], mfc='none' if k == 'pure flow' else None, ms=4.5)
a.axhspan(0, CRIT_T, color=C_KL, alpha=0.07); a.axhline(47.7, color=C_EX, lw=0.8, ls=':')
a.text(1.62, 41.8, f'below {CRIT_T}: error bars too small', fontsize=7, color=C_KL)
a.text(1.72, 48.4, 'honest: 47.7 on average', fontsize=7, color=C_LV)
a.set(ylim=(15, 51), xlabel='temperature $T$', ylabel='runs with $|\\Delta\\hat F - \\Delta F| < 2\\sigma$, of 50',
      title='are the error bars honest?')
plt.tight_layout(); plt.show()
""")
md(r"""
**The mixture's error bars pass at every temperature.** One flow trained at $T = 1$, with the seed's 5% safety net:
at each of the 21 temperatures from 0.5 to 2.5, 44 to 50 of the 50 runs contain the exact value within their own
$\pm2\sigma$ (47.7 expected for accurate error bars), and the mean z-score lies between $-0.11$ and $+0.33$. The zero
crossing of the mean curve is $\hat T^* = 1.9977 \pm 0.0034$ (bootstrap over runs), against the exact 2. Its ESS falls on both
sides of $T = 1$: 0.937 there, 0.579 at $T = 0.5$ and 0.150 at $T = 2.5$.

**Two predictions failed, and both leaned on the preliminary numbers.** I expected the high-$T$ excess of the
reimplementation, on the same flow (+1.75 standard errors at $T = 2.5$ in ten seeds), to appear here: the mean z-score at
$T = 2.5$ is $-0.11$, and $T^*$ is not above 2. At $T = 2.5$ the ten-seed mean ($-0.3313 \pm 0.0109$) and the 50-seed mean
($-0.3543 \pm 0.0043$) differ by 2.0 standard errors of their difference, which a fluctuation in ten seeds can explain.

**The pure flow's error bars fail above $T \approx 1$.** Coverage is 48 to 50 of 50 up to $T = 0.8$, 39 at $T = 1.1$,
30 at $T = 1.5$ and 22 at $T = 2$, where the mean of its runs is $+0.059 \pm 0.013$ (standard error of the mean) instead of 0
and the standard deviation of its runs is 2.3 times the average error bar they report. Raising $T$ multiplies each weight
by $e^{E(1-1/T)}$, which gives more weight to high-energy samples. A likely reason for the bias: the flow's tails in $y$
are too narrow (the seed's grid test), so weights at large $|y|$, at high energy and mostly in the soft well B, are
missing; $Z_B$ comes out low and $\Delta F$ high, more so as $T$ grows. At $T = 1$ the pure flow is borderline: 43 of 50
here, 95 of 100 in the coverage study below.
""")
code(r"""
CV = {d: np.load(CACHE / f'coverage_d{d}.npz') for d in DIMS}
CN = ['pure flow', 'fixed Gaussian', 'latent t5', 'adapted Gaussian']
cov = lambda d, k, c: int((abs(CV[d][k][:, c]) < 2).sum())
for c, lab in ((0, 'ln Z'), (1, 'Delta F')):
    print(f"{lab}: runs of 100 within +-2 sigma (mean z-score)")
    print(f"{'d':>4}" + ''.join(f'{k:>22}' for k in CN))
    for d in DIMS:
        print(f'{d:>4}' + ''.join(f"{cov(d, k, c):>12d} ({CV[d][k][:, c].mean():+.2f})" for k in CN))
    print()
print('mean sample ESS: ' + '; '.join(f'd={d}: ' + ', '.join(f'{CV[d][k][:, 2].mean():.3f}' for k in CN) for d in DIMS))
ok = True
for d in DIMS:
    for k, ref in (('pure flow', STUDY[d]['pure flow']), ('fixed Gaussian', STUDY[d]['fixed Gaussian']),
                   ('latent t5', STUDY[d]['latent t5']), ('adapted Gaussian', FU[d])):
        ok &= np.allclose(CV[d][k][:10], ref, rtol=1e-9, atol=1e-12)
check('coverage: seeds 100-109 reproduce the study rows above (rel 1e-9)', ok)
check('C1 dF: fixed and adapted Gaussians at least 90/100 at every d <= 16; every sampler below 90 at d = 32 (prediction)',
      all(cov(d, k, 1) >= CRIT_C for d in PRED_DIMS for k in ('fixed Gaussian', 'adapted Gaussian'))
      and all(cov(32, k, 1) < CRIT_C for k in CN))
check('C2 ln Z: the pure flow below 90/100 at every d, 2D included (prediction)', all(cov(d, 'pure flow', 0) < CRIT_C for d in DIMS),
      ', '.join(str(cov(d, 'pure flow', 0)) for d in DIMS))
check('C3 ln Z: fixed and adapted at least 90 at d = 2, 4; at d = 8 and 16 adapted 70-89 and fixed below 90 (prediction)',
      all(cov(d, k, 0) >= CRIT_C for d in (2, 4) for k in ('fixed Gaussian', 'adapted Gaussian'))
      and all(70 <= cov(d, 'adapted Gaussian', 0) < CRIT_C and cov(d, 'fixed Gaussian', 0) < CRIT_C for d in (8, 16)),
      'adapted ' + ', '.join(str(cov(d, 'adapted Gaussian', 0)) for d in (8, 16))
      + '; fixed ' + ', '.join(str(cov(d, 'fixed Gaussian', 0)) for d in (8, 16)))
check('C4 ln Z: latent t5 below 90/100 at every d >= 8 (prediction)', all(cov(d, 'latent t5', 0) < CRIT_C for d in (8, 16, 32)),
      ', '.join(str(cov(d, 'latent t5', 0)) for d in (8, 16, 32)))
""")
code(r"""
# FIG: bg_ext_coverage
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
off = dict(zip(CN, np.linspace(-0.05, 0.05, len(CN))))
for k in CN:
    ls, mk = ('--', 's') if k == 'pure flow' else ('-', 'o')
    xd = np.array(DIMS) * np.exp(off[k])
    kw = dict(color=COL[k], mfc='none' if k == 'pure flow' else None, ms=5)
    ax[0].plot(xd, [CV[d][k][:, 2].mean() for d in DIMS], mk + ls, label=LAB[k], **kw)
    for c, a in ((0, ax[1]), (1, ax[2])):
        a.plot(xd, [cov(d, k, c) for d in DIMS], mk + ls, **kw)
ax[0].set(ylabel='mean sample ESS fraction', ylim=(0, 1), title='ESS')
ax[0].legend(fontsize=7, loc='lower left')
for a, lab in ((ax[1], '$\\ln Z$'), (ax[2], '$\\Delta F$')):
    a.axhspan(0, CRIT_C, color=C_KL, alpha=0.07); a.axhline(95.4, color=C_EX, lw=0.8, ls=':')
    a.set(ylim=(25, 101), ylabel=f'runs of 100 with {lab} within $2\\sigma$', title=f'is the error bar on {lab} honest?')
ax[2].text(2.1, 62, f'below {CRIT_C}: error bars too small', fontsize=7, color=C_KL)
ax[2].text(4.4, 97.7, 'honest: 95.4 on average', fontsize=7, color=C_LV)
for a in ax:
    a.set(xscale='log', xticks=DIMS, xticklabels=DIMS, xlabel='dimension $d$')
    a.xaxis.set_minor_locator(plt.NullLocator())
plt.tight_layout(); plt.show()
""")
md(r"""
**$\ln Z$ fails first.** Both Gaussian mixtures pass at $d \le 8$ (the fixed one at exactly 90 at $d = 8$) and fail at
$d = 16$: 76 for the fixed Gaussian, 84 for the adapted one. Ten seeds had put the adapted Gaussian's mean z-score inside
the band at $d = 16$; a hundred show that its error bars there are too small, as the spread of 1.53 in Section 8 had
suggested. The pure flow fails at every $d$, 2D included (33 to 63), and the latent $t_5$ at every $d$ (52 to 79).

**$\Delta F$ holds to $d = 16$** for both Gaussians (92 to 97), but at $d = 16$ its mean z-score is already off zero:
$+0.49 \pm 0.10$ for the fixed Gaussian. At $d = 32$ every sampler fails, $\Delta F$ included (37 to 47, mean z-scores
$+1.9$ to $+2.3$).

**The sample ESS points the wrong way.** At $d = 8$ the pure flow's mean ESS is 0.811, above the fixed Gaussian's 0.756,
while its $\ln Z$ interval holds in 33 runs of 100 against 90.

**One prediction failed.** I expected both Gaussians to fail the $\ln Z$ criterion already at $d = 8$; they pass with 90
and 91. The other three held.
""")

# ---------------------------------------------------------------- verdict
md(r"""
## Verdict on the predictions

The question was whether a defensive component adapted to the flow keeps $\ln Z$ honest in high dimension without the
fixed Gaussian's ESS loss. Adapted through the flow's map, no: from $d = 8$ on, the latent mixtures do little better
than the pure flow. Adapted to the flow's samples, in configuration space, it is the best sampler here up to $d = 16$,
but its gain over the fixed Gaussian is small. Over 100 seeds (Section 9) its $\ln Z$ error bars hold up to $d = 8$ and
fail at $d = 16$, and at $d = 32$ nothing works. Most of the "ESS loss" was the price of seeing the large weights. The
same flow, with the seed's fixed safety net, transfers to other temperatures: its $\Delta F$ error bars pass the coverage
test from $T = 0.5$ to 2.5.

1. **Asymptotically affine to 2% between $|y| = 50$ and 100: failed as written** (3.8%). The slope drifts slowly, but
   $\tau_c$ is stable to 0.4% out to $|y| = 800$.
2. **$\tau_c$ between 1.7 and 3.5: held** (2.29, set near the barrier).
3. **The threshold formula decides convergence on the grid: held**, on both sides.
4. **$\tau = 2$ is not enough in 2D: held.**
5. **The latent t in 2D converges with an ESS within 0.02 of 0.937: failed.** It converges, with an ESS of 0.700.
6. **The latent t keeps $\ln Z$ honest at every $d \le 16$: failed** ($-1.15$ to $-1.83$ at $d = 4$ to 16).
7. **The latent t has no ESS loss: failed.** Its ESS is below the fixed Gaussian's at $d \le 8$.
8. **A single large $\tau$ fails in high $d$: held** (honest in 2D, $-1.82$ at $d = 16$).
9. **$\hat k$ separates finite from infinite variance: failed**, in both directions.

Follow-up (predictions written at 00:10, after the study above):

10. **The adapted Gaussian converges in 2D: held** ($\mathrm{ESS}_\infty = 0.9373$).
11. **Its mean z-scores are inside the band at every $d \le 16$: held**, but the spread of its z-scores at $d = 8$ and 16
    is 1.53, not 1.
12. **Its ESS beats the fixed Gaussian's by 0.05 at $d = 16$: failed** (by 0.031).
13. **Nothing is honest at $d = 32$: held.**

Second follow-up (predictions written at 04:40, after Section 8 and after seeing preliminary numbers):

14. **T1. The mixture is honest at every $T \le 1.4$: held** (44–50 of 50).
15. **T2. The mixture's $\Delta F$ is biased high at $T = 2.5$: failed** (mean z-score $-0.11$).
16. **T3. Its zero crossing lies above 2: failed** ($1.9977 \pm 0.0034$).
17. **T4. The pure flow is honest at $T = 0.5$ and not at $T \ge 1.5$, with a higher ESS than the mixture at $T \le 0.8$: held.**
18. **C1. $\Delta F$: both Gaussians honest up to $d = 16$, nothing at $d = 32$: held.**
19. **C2. $\ln Z$: the pure flow fails at every $d$: held** (33–63 of 100).
20. **C3. $\ln Z$: both Gaussians fail at $d = 8$ and 16: failed at $d = 8$.** They pass there (90, 91) and fail at 16 (76, 84).
21. **C4. $\ln Z$: the latent $t_5$ fails at every $d \ge 8$: held.**

**Where I went wrong.** I treated the flow's errors as a far-tail problem, where its extrapolated slopes set the
threshold. That analysis holds on the grid. But the variance that matters at $2\times10^5$ samples comes from a steep
drop of the flow's density near the edge of $p$'s bulk, and any component pushed through the same map inherits it.

T2 and T3 leaned on an excess of 1.75 standard errors in ten seeds, from another implementation of the sampler on the
same flow. It does not appear in 50 seeds, and the two results differ by about two standard errors.

**Not done here:** a defensive component fitted to the reweighted samples rather than the flow's own, iterated (an
adaptive importance sampler), and the effect of a larger training budget at $d = 32$.
""")
md("## Summary of checks")
code(r"""
for name, ok in CHECKS: print(f"{'PASS' if ok else 'FAIL'}  {name}")
print(f"\n{sum(ok for _, ok in CHECKS)}/{len(CHECKS)} passed   (notebook run time {time.time() - T_START:.0f} s)")
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
ExecutePreprocessor(timeout=3600, kernel_name='python3').preprocess(nb, {'metadata': {'path': str(HERE)}})
nbf.write(nb, HERE / 'BG_Extension.ipynb')
print('wrote BG_Extension.ipynb')
