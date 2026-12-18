"""Write and execute Boltzmann_Generator.ipynb. Grown one section at a time."""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor
from pathlib import Path

HERE = Path(__file__).parent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

# ---------------------------------------------------------------- intro
md(r"""
# Boltzmann Generators: Crossing a Free-Energy Barrier with a Normalizing Flow

A Brownian particle moves in the plane, $\mathbf r = (x, y)$, in contact with a bath at temperature $T$
($k_BT = 1$ at $\beta = 1$). Its potential is a double well along $x$ with a transverse harmonic mode $y$:
$$
E(x, y) = a\,(x^2-1)^2 + c\,s(x) + \tfrac12\, e^{-\lambda s(x)}\, y^2, \qquad s(x) = \tanh x,
\qquad a = 8,\ c = 1,\ \lambda = 1 .
$$
Well A ($x<0$) is lower in energy and stiff in $y$. Well B ($x>0$) is higher by $\Delta E \approx 1.52$ but soft in
$y$, so it carries more entropy, and $\Delta F = F_B - F_A$ is not $\Delta E$. The barrier is about $8\,k_BT$.

**The question.** What is the free-energy difference $\Delta F$ between the wells, and what is $Z$ itself? A
Langevin simulation samples the right distribution in the long run, but it crosses the barrier too rarely to
weigh the two wells, and it never gives $Z$, because its samples come without their probabilities.

**The method** (Noé, Olsson, Köhler and Wu, *Science* 365, eaaw1147 (2019)). A normalizing flow
$\mathbf r = f_\theta(\mathbf z)$ maps a latent Gaussian $\mathbf z \sim \mathcal N(0, I_2)$ to configurations. Because
$f_\theta$ is invertible, the change-of-variables formula gives the exact density $q_\theta(\mathbf r)$ of every sample.
Reweighting with $w = e^{-\beta E(\mathbf r)}/q_\theta(\mathbf r)$ then gives exact averages from an imperfect flow,
$Z = \mathbb E_q[w]$, and $\Delta F = -T\ln\big(\sum_B w / \sum_A w\big)$. The flow is a learned importance-sampling
proposal, and training only controls the variance.

**Why 2D.** Integrating out $y$ (Gaussian at fixed $x$) leaves a 1D integral, so every target has an exact value.
Both $p(\mathbf r) = e^{-\beta E}/Z$ and the flow's $q_\theta$ can also be evaluated on a grid, which gives exact
$\mathrm{KL}(q\|p)$, $\mathrm{KL}(p\|q)$ and $\int p^2/q$ for any trained flow.

| training mode | uses | loss | expected to get right |
|---|---|---|---|
| reverse KL (Step 3) | the energy only | $\beta F_q = \mathbb E_q[\beta E + \log q] \ge -\ln Z$ | the shape of whatever well it finds |
| forward KL (Step 4) | Langevin samples | $-\mathbb E_{\rm data}[\log q]$ | which wells exist, but not their ratio |
| Boltzmann generator (Step 5) | both, in sequence | forward KL, then reverse KL | both, after reweighting |
""")
code(r"""
import numpy as np, matplotlib.pyplot as plt, torch, time, copy
import bg, flows

torch.set_default_dtype(torch.float64)
# one colour per entity, used in every figure
C_EX, C_LV, C_KL, C_ML, C_BG = '#222222', '#8a8a85', '#eb6834', '#2a78d6', '#1baf7a'
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'lines.linewidth': 1.6, 'legend.frameon': False})

CHECKS = []
def check(name, ok, detail=''):
    CHECKS.append((name, bool(ok)))
    print(f"CHECK {name}: {'PASS' if ok else 'FAIL'}   {detail}")

T_START = time.time()
""")

# ---------------------------------------------------------------- step 1
md(r"""
## 1. The exact side and the Langevin baseline

At fixed $x$, $y$ is Gaussian with variance $e^{\lambda s(x)}/\beta$. Integrating it out,
$$
Z = \int dx\; e^{-\beta[a(x^2-1)^2 + c\,s(x)]}\,\sqrt{2\pi e^{\lambda s(x)}/\beta},
\qquad
F(x) = a(x^2-1)^2 + \big(c - \tfrac{\lambda T}{2}\big)\, s(x) + \text{const}.
$$
The entropy of the $y$ mode acts on $x$ as an extra tilt $-\tfrac{\lambda T}{2} s(x)$. At $T^* = 2c/\lambda = 2$ the
two tilts cancel, $F(x)$ is even, and $\Delta F = 0$ exactly. Expanding about the minima gives
$\Delta F \approx (2c - \lambda T)\tanh 1$.

All CHECKs in this section are exact up to quadrature, except the Langevin ones, which are Monte Carlo CHECKs
against their own error bars.
""")
code(r"""
ex = bg.exact()
print(f"{'T':>4} {'ln Z':>10} {'ln Z_A':>10} {'ln Z_B':>10} {'dF':>9} {'p_B':>8} {'(2c-lam T)tanh1':>16}")
for T in (0.5, 1, 2, 3):
    e = bg.exact(beta=1 / T)
    print(f"{T:4} {e['lnZ']:10.6f} {e['lnZA']:10.6f} {e['lnZB']:10.6f} {e['dF']:9.5f} {e['pB']:8.5f} "
          f"{(2 * bg.C - bg.LAM * T) * np.tanh(1):16.5f}")

Rc, Xc, Yc, dAc = bg.grid(xlim=2.5, ylim=12.0, nx=1001, ny=2401)
lnZ_grid = np.log(np.exp(-bg.energy(Rc).numpy()).sum() * dAc)
check('1D quadrature ln Z equals the 2D grid', abs(lnZ_grid - ex['lnZ']) < 1e-8,
      f"1D {ex['lnZ']:.10f}, grid {lnZ_grid:.10f}")
dF_star = bg.exact(beta=1 / (2 * bg.C / bg.LAM))['dF']
check('Delta F = 0 at T* = 2c/lambda', abs(dF_star) < 1e-10, f'{dF_star:.1e}')
lap = (2 * bg.C - bg.LAM) * np.tanh(1)
check('(2c - lambda T) tanh 1 is within 0.03 of Delta F at T = 1', abs(lap - ex['dF']) < 0.03,
      f"{lap:.4f} vs {ex['dF']:.4f}")

r = (torch.randn(500, 2) * torch.tensor([1.5, 3.0])).requires_grad_(True)
g = torch.autograd.grad(bg.energy(r).sum(), r)[0].numpy()
fx, fy = bg.force(*r.detach().numpy().T)
check('analytic force equals -grad E from autograd', np.abs(np.c_[fx, fy] + g).max() < 1e-10,
      f'max diff {np.abs(np.c_[fx, fy] + g).max():.1e}')
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
x, y = np.linspace(-1.8, 1.8, 361), np.linspace(-4.5, 4.5, 361)
Xp, Yp = np.meshgrid(x, y, indexing='ij')
Ep = bg.energy(torch.tensor(np.c_[Xp.ravel(), Yp.ravel()])).numpy().reshape(Xp.shape)
cs = ax[0].contourf(Xp, Yp, np.minimum(Ep, 12), levels=np.arange(-1, 12.5, 0.75), cmap='Greys_r')
ax[0].contour(Xp, Yp, Ep, levels=[0, 1, 2, 4], colors='w', linewidths=0.6)
fig.colorbar(cs, ax=ax[0], label='$E(x,y)$ (clipped at 12)')
for xw, lab in [(-1, 'A'), (1, 'B')]:
    ax[0].text(xw, 3.7, lab, ha='center', fontsize=12, bbox=dict(fc='w', ec='none', alpha=0.8))
ax[0].set(xlabel='$x$', ylabel='$y$', title='potential: B is higher but wider in $y$'); ax[0].grid(False)
xs = np.linspace(-1.6, 1.6, 801)
for T, ls in [(0.5, ':'), (1, '-'), (2, '--'), (3, '-.')]:
    F = bg.pmf(xs, beta=1 / T)
    ax[1].plot(xs, F - F.min(), ls, color=C_EX, label=f'$T={T}$')
ax[1].set(xlabel='$x$', ylabel='$F(x) - F_{\\min}$', ylim=(-0.3, 10), title='free-energy profile: the tilt flips at $T^*=2$')
ax[1].legend(); plt.tight_layout(); plt.show()
""")
md(r"""
**Langevin.** Overdamped Euler–Maruyama with $\Delta t = 10^{-3}$. Inside well A the dynamics relaxes quickly, so
the in-well averages should match the exact conditional averages. Walkers that stay in A for the whole run sample
$p$ restricted to A. With 500 walkers the Monte Carlo error on $\langle x\rangle_A$ is about $4\times10^{-4}$. A
separate run at $\Delta t = 2.5\times10^{-4}$ (not shown) put the Euler bias at the same size or smaller, so the
3$\sigma$ CHECK below is a fair one.
""")
code(r"""
rng = np.random.default_rng(5)
xA, y2A = bg.well_A_averages()
traj = bg.langevin(np.tile([-1.0, 0.0], (500, 1)), 12_000, 1e-3, rng)[100:]  # saved every 0.02; drop t < 2
stay = (traj[:, :, 0] < 0).all(0)
mx, my = traj[:, stay, 0].mean(0), (traj[:, stay, 1]**2).mean(0)
ex_, ey_ = mx.std(ddof=1) / np.sqrt(stay.sum()), my.std(ddof=1) / np.sqrt(stay.sum())
print(f'{stay.mean():.1%} of walkers never left A in 12 time units')
check('Langevin <x>_A matches the exact conditional average (MC)', abs(mx.mean() - xA) < 3 * ex_,
      f'{mx.mean():.5f} +- {ex_:.5f} vs {xA:.5f}')
check('Langevin <y^2>_A matches the exact conditional average (MC)', abs(my.mean() - y2A) < 3 * ey_,
      f'{my.mean():.5f} +- {ey_:.5f} vs {y2A:.5f}')

traj1 = bg.langevin(np.tile([-1.0, 0.0], (400, 1)), 10_000, 1e-3, rng, a=1.0)
pB_w = (traj1[250:, :, 0] > 0).mean(0)
pB1, e1 = pB_w.mean(), pB_w.std(ddof=1) / np.sqrt(len(pB_w))
check('with the barrier lowered to a = 1, Langevin reaches the exact p_B (MC)',
      abs(pB1 - bg.exact(a=1.0)['pB']) < 3 * e1, f"{pB1:.4f} +- {e1:.4f} vs {bg.exact(a=1.0)['pB']:.4f}")
""")
code(r"""
t0 = time.time()
M = 1000
runs = {}
for name, x0, a in [('A, a=8', -1.0, 8.0), ('B, a=8', 1.0, 8.0), ('A, a=1', -1.0, 1.0)]:
    tr = bg.langevin(np.tile([x0, 0.0], (M, 1)), 20_000, 1e-3, rng, a=a, every=100)
    runs[name] = (tr[:, :, 0] > 0).mean(1)
t = 0.1 * np.arange(1, 201)
print(f'Langevin, 3 x {M} walkers x 20 000 steps: {time.time() - t0:.1f} s')

fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(t, runs['A, a=8'], color=C_LV, label='start in A, $a=8$')
ax.plot(t, runs['B, a=8'], '--', color=C_LV, label='start in B, $a=8$')
ax.plot(t, runs['A, a=1'], ':', color=C_LV, label='start in A, $a=1$')
ax.axhline(ex['pB'], color=C_EX, lw=1, label=f"exact $p_B$, $a=8$ ({ex['pB']:.3f})")
ax.axhline(bg.exact(a=1.0)['pB'], color=C_EX, lw=1, ls=':', label='exact $p_B$, $a=1$')
ax.set(xlabel='time', ylabel='fraction of walkers in B', title='Langevin remembers where it started')
ax.legend(fontsize=8, loc='center', bbox_to_anchor=(0.5, 0.66), ncol=2); plt.tight_layout(); plt.show()
check('demonstration: at a = 8 Langevin is not ergodic by t = 20 (the two starts disagree by > 0.5)',
      runs['B, a=8'][-1] - runs['A, a=8'][-1] > 0.5,
      f"p_B(t=20) = {runs['A, a=8'][-1]:.3f} from A, {runs['B, a=8'][-1]:.3f} from B")
""")
md(r"""
At $a = 1$ the walkers forget their start within a few time units. At $a = 8$, after 20 time units ($2\times10^4$
steps), about 3% of the walkers started in A are in B, and about 95% of those started in B are still there. The
true answer is 32%. Kramers' rate goes like $e^{-\beta\Delta E^\ddagger}$, so every unit of barrier
multiplies the wait by $e$.
""")

# ---------------------------------------------------------------- step 2
md(r"""
## 2. The flow and its exact checks

RealNVP: $K = 8$ affine coupling layers with alternating masks. A layer keeps one component $u_i$ of its input and
maps the other as $u_j \to u_j e^{s(u_i)} + t(u_i)$, where $s$ and $t$ come from a small MLP (width 32, tanh), and
$s$ is soft-clamped to $|s| < 2$. Its log-determinant is $s(u_i)$. The last layer of each MLP starts at zero, so the
untrained flow is the identity.

The CHECKs use a flow whose weights are randomly perturbed, not the identity, so that they test something.
They are exact up to float64 round-off, except the last, which is a Monte Carlo CHECK.
""")
code(r"""
torch.manual_seed(0)
f_rand = flows.Flow()
with torch.no_grad():
    for p in f_rand.parameters(): p.add_(0.2 * torch.randn_like(p))

z = torch.randn(2000, 2)
r, ld_f = f_rand(z)
z2, ld_i = f_rand.inverse(r)
check('f^{-1}(f(z)) = z', (z2 - z).abs().max() < 1e-10, f'max |dz| = {(z2 - z).abs().max():.1e}')
dev = max(abs(torch.logdet(torch.autograd.functional.jacobian(lambda u: f_rand(u[None])[0][0], zi)).item()
              - f_rand(zi[None])[1].item()) for zi in z[:20])
check('summed log-det equals log det of the autograd Jacobian', dev < 1e-10, f'max diff {dev:.1e}')

Rb, Xb, Yb, dAb = bg.grid(xlim=2.5, ylim=2.5, nx=1001, ny=1001)
mass = np.exp(flows.log_q_on(f_rand, Rb)).sum() * dAb
rs, _ = flows.reweight(f_rand, 400_000)
frac = (np.abs(rs) < 2.5).all(1).mean()
err = np.sqrt(frac * (1 - frac) / len(rs))
check('grid integral of q over [-2.5,2.5]^2 equals the fraction of samples landing there (MC)',
      abs(mass - frac) < 3 * err, f'grid {mass:.5f}, samples {frac:.5f} +- {err:.5f}')
""")
md(r"""
The last CHECK is the strongest of the three. It compares the density computed through $f^{-1}$ with the
distribution produced through $f$. The box holds only part of the perturbed flow's mass, so this tests the density
itself and not just that it integrates to 1.
""")

# ---------------------------------------------------------------- step 3
md(r"""
## 3. Training by energy alone: reverse KL and mode collapse

Minimize $\mathcal L_{\rm KL} = \mathbb E_{\mathbf z}\big[\beta E(f(\mathbf z)) + \log q(f(\mathbf z))\big] = \beta F_q$.
No data is used. The gradient goes through $f$ by reparameterization. Since $\mathrm{KL}(q\|p) = \beta F_q + \ln Z
\ge 0$, the loss is an upper bound, $\beta F_q \ge -\ln Z$.

**The prediction.** Suppose the flow ends up equal to $p$ restricted to one well, $q = p\,\mathbb 1_A / p_A$. Then
$\beta F_q = -\ln Z_A$ and $\mathrm{KL}(q\|p) = \ln(Z/Z_A) = 0.38891$. That is a local minimum of the loss, and the
flow can sit in it forever.

Batch 512, 1500 Adam steps, learning rate $2\times10^{-3}$ with cosine decay. The CHECKs on the converged loss
and on the grid KL are training CHECKs with a stated tolerance of 0.01.
""")
code(r"""
t0 = time.time()
f_kl = flows.Flow()
h_kl = flows.train(f_kl, 1500, w_kl=1.0, seed=0)
print(f'reverse-KL training: {time.time() - t0:.1f} s')

Rg, Xg, Yg, dAg = bg.grid()  # [-2.2, 2.2] x [-12, 12]; p is below e^-100 outside
lp = (-bg.energy(Rg) - ex['lnZ']).numpy()
lq_kl = flows.log_q_on(f_kl, Rg)
g_kl = bg.grid_stats(lp, lq_kl, Xg, dAg)
r_kl, lw_kl = flows.reweight(f_kl, 200_000)
Fq_kl, Fq_err = -lw_kl.mean(), lw_kl.std() / np.sqrt(len(lw_kl))

check('beta F_q >= -ln Z at every logged step (batch estimates)', (h_kl[:, 2] > -ex['lnZ']).all(),
      f"lowest {h_kl[:, 2].min():.4f} vs -ln Z = {-ex['lnZ']:.4f}")
check('converged beta F_q equals -ln Z_A (mode-collapse prediction, tol 0.01)', abs(Fq_kl + ex['lnZA']) < 0.01,
      f"{Fq_kl:.5f} +- {Fq_err:.5f} vs {-ex['lnZA']:.5f}")
check('grid KL(q||p) equals ln(Z/Z_A) (tol 0.01)', abs(g_kl['kl_qp'] - (ex['lnZ'] - ex['lnZA'])) < 0.01,
      f"{g_kl['kl_qp']:.5f} vs {ex['lnZ'] - ex['lnZA']:.5f}")
check('the flow has collapsed: grid mass of q in B below 1e-3', g_kl['qB'] < 1e-3, f"q_B = {g_kl['qB']:.2e}")
print(f"grid KL(p||q) = {g_kl['kl_pq']:.2f}: the other direction sees the missing well")
""")
md(r"""
**Why it collapses, and why reweighting cannot save it.** The expectation in $\mathcal L_{\rm KL}$ is over
$\mathbf r\sim q$. A region where $q$ has no mass contributes nothing to the loss and nothing to its gradient, so
once the flow has settled into A, the existence of B is invisible to it. Reweighting cannot repair this either.
The weights in B would be enormous, $w = Z\,p/q$ with $q \approx 0$, but no sample ever lands there, so
$\sum_B w = 0$ and $\Delta\hat F = \infty$. The other KL direction, $\mathrm{KL}(p\|q)$, is an expectation over $p$,
and it is large exactly where $q$ misses mass. That direction needs samples from $p$, which is what Step 4 uses.
""")

# ---------------------------------------------------------------- step 4
md(r"""
## 4. Training by data alone: forward KL on Langevin samples

The data are 500 Langevin walkers started in each well, run for 12 time units, with the first 2 discarded. The
Langevin runs barely cross the barrier, so the data are about 50/50 between the wells, while the true $p_B$ is
0.322. Minimizing $-\mathbb E_{\rm data}[\log q]$ (2000 steps) fits the data, wrong ratio included.
""")
code(r"""
rng = np.random.default_rng(6)
r0 = np.r_[np.tile([-1.0, 0.0], (500, 1)), np.tile([1.0, 0.0], (500, 1))]
data = torch.tensor(bg.langevin(r0, 12_000, 1e-3, rng)[100:].reshape(-1, 2))
fB_data = (data[:, 0] > 0).double().mean().item()
print(f'{len(data)} training configurations, fraction in B = {fB_data:.3f} (Boltzmann: {ex["pB"]:.3f})')

t0 = time.time()
f_ml = flows.Flow()
h_ml = flows.train(f_ml, 2000, data=data, w_ml=1.0, seed=1)
print(f'forward-KL training: {time.time() - t0:.1f} s')
lq_ml = flows.log_q_on(f_ml, Rg)
g_ml = bg.grid_stats(lp, lq_ml, Xg, dAg)
dF_q = -np.log(g_ml['qB'] / (1 - g_ml['qB']))
check('the ML flow reproduces the data ratio, not the Boltzmann one (tol 0.02)', abs(g_ml['qB'] - fB_data) < 0.02,
      f"grid q_B = {g_ml['qB']:.3f}, data {fB_data:.3f}")
print(f"Delta F read off q without reweighting: {dF_q:.3f}   (exact {ex['dF']:.4f})")

r_ml, lw_ml = flows.reweight(f_ml, 200_000)
e_ml = bg.estimates(lw_ml, r_ml[:, 0] > 0)
check('reweighting moves Delta F from ~0 to within 0.03 of exact', abs(e_ml['dF'] - ex['dF']) < 0.03,
      f"{e_ml['dF']:.4f} +- {e_ml['dF_err']:.4f} vs {ex['dF']:.4f}")
ceil = 1 / (ex['pB']**2 / g_ml['qB'] + (1 - ex['pB'])**2 / (1 - g_ml['qB']))
print(f"sample ESS = {e_ml['ess']:.3f}; with these well masses, even perfect in-well shapes give at most {ceil:.3f}")
""")
md(r"""
Reweighting turns the wrong ratio into the right $\Delta F$, which is the whole point of having $q$ exactly. The
ceiling printed above comes from Cauchy–Schwarz inside each well:
$\int p^2/q \ge p_A^2/q_A + p_B^2/q_B$. A flow whose well masses are wrong pays for it in variance, however good its
shapes are. Whether the error bar quoted here can be trusted is the subject of the next section.
""")

# ---------------------------------------------------------------- step 5
md(r"""
## 5. The Boltzmann generator, and are the error bars honest?

Start from the ML flow and fine-tune it with the reverse KL alone (1500 steps). Both wells now have samples, so the
KL gradient can move mass between them. It pushes $q_B$ toward $p_B$, the opposite of Step 3, where the flow never
saw B.
""")
code(r"""
t0 = time.time()
f_bg = copy.deepcopy(f_ml)
h_bg = flows.train(f_bg, 1500, w_kl=1.0, seed=3)
print(f'reverse-KL fine-tuning: {time.time() - t0:.1f} s')
lq_bg = flows.log_q_on(f_bg, Rg)
g_bg = bg.grid_stats(lp, lq_bg, Xg, dAg)
check('fine-tuning keeps both wells and halves the distance of q_B from p_B',
      g_bg['qB'] > 0.2 and abs(g_bg['qB'] - ex['pB']) < 0.5 * abs(g_ml['qB'] - ex['pB']),
      f"q_B: {g_ml['qB']:.3f} -> {g_bg['qB']:.3f} (p_B = {ex['pB']:.3f})")
check('fine-tuning lowers both grid KLs', g_bg['kl_qp'] < g_ml['kl_qp'] and g_bg['kl_pq'] < g_ml['kl_pq'],
      f"KL(q||p) {g_ml['kl_qp']:.4f} -> {g_bg['kl_qp']:.4f}, KL(p||q) {g_ml['kl_pq']:.4f} -> {g_bg['kl_pq']:.4f}")
""")
md(r"""
**Finite variance.** The importance weights $w = Z\,p/q$ have finite variance only if $\int p^2/q < \infty$, and then
the ESS fraction tends to $1/\int p^2/q$. On the grid this integral can be computed exactly. If it depends on how
far the grid extends in $y$, it is infinite.
""")
code(r"""
EPS = 0.05
print(f"{'y range':>8} {'ML flow':>12} {'BG flow':>12} {'BG + mixture':>14}")
p2q = {}
for ylim in (8, 12, 16):
    R2, X2, Y2, dA2 = bg.grid(ylim=ylim, ny=100 * ylim + 1)
    lp2 = (-bg.energy(R2) - ex['lnZ']).numpy()
    p2q[ylim] = [bg.grid_stats(lp2, flows.log_q_on(f, R2, eps=e), X2, dA2)['int_p2q']
                 for f, e in [(f_ml, 0), (f_bg, 0), (f_bg, EPS)]]
    print(f'{ylim:>8} {p2q[ylim][0]:12.3e} {p2q[ylim][1]:12.3e} {p2q[ylim][2]:14.8f}')
check('pure flows: int p^2/q grows by > 10 orders of magnitude from |y| < 8 to |y| < 16 (infinite variance)',
      all(p2q[16][k] > 1e10 * p2q[8][k] for k in (0, 1)))
check('defensive mixture: int p^2/q is the same for |y| < 12 and |y| < 16 (rel 1e-6)',
      abs(p2q[16][2] / p2q[12][2] - 1) < 1e-6, f'ESS_inf = {1 / p2q[16][2]:.4f}')
""")
md(r"""
Every pure flow has infinite-variance weights. The divergence comes from large $|y|$, where the flow's Gaussian
tails are narrower than $p$'s by more than a factor $\sqrt2$, so $p^2/q$ grows like $e^{+\alpha y^2}$. No sample ever
goes there, which is why the sample ESS looks healthy. The estimator still converges, but its error bar is
meaningless, and estimates tend to come out low because the rare large weights are missing.

**Defensive importance sampling** (Hesterberg 1995). Sample instead from
$q_{\rm mix} = (1-\varepsilon)\,q_\theta + \varepsilon\,\mathcal N(0, 2^2 I)$, with $\varepsilon = 0.05$. Then
$p/q_{\rm mix} \le p/(\varepsilon\,\mathcal N)$. The broad Gaussian's $y$ variance, 4, exceeds half of $p$'s largest
$y$ variance, $e^{1}/2 = 1.36$, so the integral is finite. The flow is still used exactly; 5% of the samples insure
the tails.

The z-score test below repeats the whole estimate with 10 independent seeds. Honest error bars give z-scores with
mean 0 and spread 1.
""")
code(r"""
def zscores(flow, eps, ex_=ex, seeds=range(100, 110), n=200_000):
    # rows: z(ln Z), z(dF), sample ESS, dF error bar
    out = []
    for s in seeds:
        r, lw = flows.reweight(flow, n, eps=eps, seed=s)
        e = bg.estimates(lw, r[:, 0] > 0)
        out.append([(e['lnZ'] - ex_['lnZ']) / e['lnZ_err'], (e['dF'] - ex_['dF']) / e['dF_err'], e['ess'], e['dF_err']])
    return np.array(out)

t0 = time.time()
Zp, Zm = zscores(f_bg, 0.0), zscores(f_bg, EPS)
print(f'z-score study, 2 x 10 runs of 2e5 samples: {time.time() - t0:.1f} s')
for tag, Zs in [('pure flow', Zp), ('mixture', Zm)]:
    print(f"{tag:10s} z(ln Z): mean {Zs[:, 0].mean():+.2f} sd {Zs[:, 0].std(ddof=1):.2f}   "
          f"z(dF): mean {Zs[:, 1].mean():+.2f} sd {Zs[:, 1].std(ddof=1):.2f}   "
          f"sample ESS {Zs[:, 2].min():.3f} to {Zs[:, 2].max():.3f}")
ok = all(abs(Zm[:, k].mean()) < 3 / np.sqrt(10) and 0.4 < Zm[:, k].std(ddof=1) < 1.8 for k in (0, 1))
check('mixture z-scores have mean 0 (within 3/sqrt(10)) and spread near 1 (MC)', ok)
check('mixture sample ESS equals the grid value 1/int p^2/q_mix (tol 0.02)',
      abs(Zm[:, 2].mean() - 1 / p2q[16][2]) < 0.02, f'{Zm[:, 2].mean():.4f} vs {1 / p2q[16][2]:.4f}')
""")
code(r"""
print(f"{'flow':22s} {'ln Z':>18s} {'Delta F':>18s} {'ESS':>7s}")
print(f"{'exact':22s} {ex['lnZ']:18.5f} {ex['dF']:18.5f}")
final = {}
for tag, f in [('reverse KL only (3)', f_kl), ('forward KL only (4)', f_ml), ('Boltzmann gen. (5)', f_bg)]:
    r, lw = flows.reweight(f, 400_000, eps=EPS, seed=7)
    final[tag] = e = bg.estimates(lw, r[:, 0] > 0)
    print(f"{tag:22s} {e['lnZ']:10.5f} +- {e['lnZ_err']:.5f} {e['dF']:10.5f} +- {e['dF_err']:.5f} {e['ess']:7.3f}")
e = final['Boltzmann gen. (5)']
check('Boltzmann generator: ln Z within 3 sigma of exact (MC)', abs(e['lnZ'] - ex['lnZ']) < 3 * e['lnZ_err'],
      f"{(e['lnZ'] - ex['lnZ']) / e['lnZ_err']:+.2f} sigma")
check('Boltzmann generator: Delta F within 3 sigma of exact (MC)', abs(e['dF'] - ex['dF']) < 3 * e['dF_err'],
      f"{(e['dF'] - ex['dF']) / e['dF_err']:+.2f} sigma")
""")
md(r"""
All three flows, with the mixture, give unbiased answers. They differ only in variance, through the ESS. Even the
collapsed flow of Step 3 is rescued: the 5% broad component puts a few samples in B, and their large weights
account for the whole well. But its ESS is a few percent, so its error bars are an order of magnitude wider.
""")
code(r"""
fig, ax = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
panels = [('exact $p$', lp, C_EX), ('reverse KL only', lq_kl, C_KL), ('forward KL only', lq_ml, C_ML),
          ('Boltzmann generator', lq_bg, C_BG)]
sub = (slice(None, None, 2), slice(None, None, 2))
for a, (title, l, c) in zip(ax, panels):
    pc = a.pcolormesh(Xg[sub], Yg[sub], np.maximum(l.reshape(Xg.shape)[sub], -12), cmap='Greys', shading='auto',
                      vmin=-12, vmax=1)
    a.contour(Xg[sub], Yg[sub], lp.reshape(Xg.shape)[sub], levels=[-8, -4, -1], colors=C_EX, linewidths=0.5)
    qB = np.exp(l)[Xg.ravel() > 0].sum() * dAg
    a.set(title=f'{title}\nmass in B = {qB:.3f}', xlabel='$x$', ylim=(-5, 5), xlim=(-1.8, 1.8)); a.grid(False)
    for s in a.spines.values(): s.set_color(c)
ax[0].set_ylabel('$y$')
fig.colorbar(pc, ax=ax, label='log density (clipped at -12)', shrink=0.9); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(h_kl[:, 0], h_kl[:, 2], color=C_KL, label='reverse KL from identity (Step 3)')
ax[0].plot(h_bg[:, 0], h_bg[:, 2], color=C_BG, label='reverse KL after ML (Step 5)')
ax[0].axhline(-ex['lnZA'], color=C_EX, ls='--', lw=1, label='$-\\ln Z_A$: one well only')
ax[0].axhline(-ex['lnZ'], color=C_EX, lw=1, label='$-\\ln Z$: the bound')
ax[0].set(xlabel='step', ylabel='$\\beta F_q$ (batch estimate)', ylim=(-0.7, 1.5), title='variational free energy')
ax[0].legend(fontsize=8)
xs = np.linspace(-1.5, 1.5, 61)
r, lw = flows.reweight(f_bg, 400_000, eps=EPS, seed=8)
w = np.exp(lw - lw.max())
h, edges = np.histogram(r[:, 0], bins=xs, weights=w)
hq, _ = np.histogram(r_ml[:, 0], bins=xs)
xc = 0.5 * (edges[1:] + edges[:-1]); dx = xs[1] - xs[0]
F_rw = -np.log(h / (w.sum() * dx)); F_q = -np.log(hq / (len(r_ml) * dx))
xf = np.linspace(-1.5, 1.5, 601)
ax[1].plot(xf, bg.pmf(xf), color=C_EX, label='exact $F(x)$')
ax[1].plot(xc, F_q, 'o', ms=3, color=C_ML, label='forward-KL flow, not reweighted')
ax[1].plot(xc, F_rw, 's', ms=3, mfc='none', color=C_BG, label='Boltzmann generator, reweighted')
ax[1].set(xlabel='$x$', ylabel='$F(x) = -T\\ln p(x)$', ylim=(-2.5, 6), title='free-energy profile')
ax[1].legend(fontsize=8); plt.tight_layout(); plt.show()
""")
md(r"""
**Reading the figures.** The reverse-KL flow is a good model of well A and has no B at all. The forward-KL flow
has both wells at equal mass. In the profile its two minima sit at the same depth, which is the 50/50 data ratio,
not physics. The Boltzmann generator has the right masses before reweighting, and after reweighting its profile lies
on the exact curve. The profile has no points at the barrier top because no sample goes there.

Both two-well flows show thin filaments across the barrier. An affine coupling layer cannot split one Gaussian
into two blobs without leaving a connecting sheet, so RealNVP pays for bimodality with a little mass where
$p \approx 0$. That mass costs ESS but not bias. More expressive flows, such as splines, mostly remove it.

The z-score study shows what infinite variance looks like in practice. Across seeds the pure flow's sample ESS
jumped between about 0.3 and 0.9, and its $\ln\hat Z$ came out low on average. With 5% of the samples drawn from the
broad Gaussian, the ESS is stable, it agrees with the exact grid value, and the error bars mean what they say.
""")

# ---------------------------------------------------------------- step 6
md(r"""
## 6. The same flow as an MCMC proposal

Reweighting is not the only way to use $q_\theta$. In **independence Metropolis**, every proposal is a fresh,
independent draw $\mathbf r' \sim q_{\rm mix}$, and it is accepted with probability $\min(1, w'/w)$, with the same
weights as before. The chain samples $p$ exactly. A proposal can land in either well regardless of where the chain
is now, so the barrier no longer matters. The chain gives unweighted samples, so $\Delta F$ comes from counting the
wells, $-T\ln(N_B/N_A)$, and $Z$ is not available. The error bar comes from batch means over the chain (20 batches
of $2\times10^4$ steps, much longer than the chain's memory). This is a Monte Carlo CHECK.
""")
code(r"""
r6, lw6 = flows.reweight(f_bg, 400_000, eps=EPS, seed=9)
idx, acc = bg.independence_metropolis(lw6, np.random.default_rng(9))
inB_chain = r6[idx, 0] > 0
e_ch, e_is = bg.estimates(np.zeros(len(idx)), inB_chain), bg.estimates(lw6, r6[:, 0] > 0)
switches = np.count_nonzero(np.diff(inB_chain))
print(f"acceptance rate {acc:.3f}  (sample ESS of the same proposals: {e_is['ess']:.3f})")
print(f"the chain switched wells {switches} times in {len(idx)} steps "
      f"(a Langevin walker in Step 1 crossed with probability ~0.03 in 20 000 steps)")
print(f"Delta F: chain {e_ch['dF']:.4f} +- {e_ch['dF_err']:.4f}, reweighting {e_is['dF']:.4f} +- {e_is['dF_err']:.4f}, "
      f"exact {ex['dF']:.4f}")
check('independence Metropolis: Delta F from counting wells within 3 sigma of exact (MC)',
      abs(e_ch['dF'] - ex['dF']) < 3 * e_ch['dF_err'], f"{(e_ch['dF'] - ex['dF']) / e_ch['dF_err']:+.2f} sigma")
""")
md(r"""
The acceptance rate and the ESS measure the same thing, how close $q$ is to $p$. A rejected proposal repeats the
current state, which is how a heavy weight turns into a chain that sticks. The chain is a little noisier than
reweighting for the same proposals, because repeats carry less information than weights, but it needs no
weights downstream, and its samples can feed any analysis written for ordinary MCMC.
""")

# ---------------------------------------------------------------- step 7
md(r"""
## 7. Beyond the grid: harmonic solvent modes

In 2D a grid does everything the flow does. So add $d-2$ harmonic "solvent" modes,
$\tfrac12\sum_{i\ge 3} k_i r_i^2$, with stiffnesses log-spaced from $1/4$ to $4$. They don't couple to $x$, so
$\Delta F$ is unchanged, and $\ln Z$ gains the exact term $\sum_i \tfrac12\ln(2\pi/\beta k_i)$. A grid in 16
dimensions is out of the question, but the exact answers are still known.

The training data are the same Langevin $(x, y)$ configurations, with the solvent modes drawn from their exact
Gaussian, as if the solvent were already equilibrated. Each flow gets the same budget as in 2D: 2000 forward-KL
steps, then 1500 reverse-KL steps. Each $d$ is then tested with the 10-seed z-score study, using the mixture.
""")
code(r"""
t0 = time.time()
dims, study = [2, 4, 8, 16], {}
for d in dims:
    if d == 2:
        f = f_bg
    else:
        torch.manual_seed(10 + d)
        k = torch.tensor(bg.solvent_k(d - 2))
        data_d = torch.cat([data, torch.randn(len(data), d - 2) / k.sqrt()], 1)
        f = flows.Flow(dim=d)
        flows.train(f, 2000, data=data_d, w_ml=1.0, seed=1)
        flows.train(f, 1500, w_kl=1.0, seed=3)
    study[d] = (zscores(f, EPS, ex_=bg.exact(dim=d)), zscores(f, 0.0, ex_=bg.exact(dim=d)))
print(f'dimension study: {time.time() - t0:.0f} s\n')
print(f"{'d':>3} {'ESS':>6} {'dF error':>9} {'z(dF) mean':>11} {'z(lnZ) mean':>12} {'z(lnZ) mean, pure flow':>23}")
for d in dims:
    m, pure = study[d]
    print(f"{d:>3} {m[:, 2].mean():6.3f} {m[:, 3].mean():9.4f} {m[:, 1].mean():+11.2f} {m[:, 0].mean():+12.2f} "
          f"{pure[:, 0].mean():+23.2f}")
check('every d: mixture Delta F z-scores have mean 0 within 3/sqrt(10) (MC)',
      all(abs(study[d][0][:, 1].mean()) < 3 / np.sqrt(10) for d in dims))
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(dims, [study[d][0][:, 2].mean() for d in dims], 'o-', color=C_BG, label='mixture')
ax[0].plot(dims, [study[d][1][:, 2].mean() for d in dims], 's--', color=C_BG, mfc='none', label='pure flow')
ax[0].set(xscale='log', xticks=dims, xticklabels=dims, xlabel='dimension $d$', ylabel='sample ESS fraction',
          ylim=(0, 1), title='the same budget buys less in higher $d$'); ax[0].legend()
for k, (lab, mk) in enumerate([('$\\ln Z$', 'o'), ('$\\Delta F$', 'D')]):
    for j, (tag, ls) in enumerate([('mixture', '-'), ('pure flow', '--')]):
        z = [study[d][j][:, k] for d in dims]
        ax[1].errorbar(dims, [v.mean() for v in z], yerr=[v.std(ddof=1) / np.sqrt(len(v)) for v in z],
                       fmt=mk + ls, color=C_BG if k == 0 else C_ML, mfc='none' if j else None, capsize=3,
                       label=f'{lab}, {tag}')
ax[1].axhspan(-3 / np.sqrt(10), 3 / np.sqrt(10), color=C_LV, alpha=0.15)
ax[1].axhline(0, color=C_EX, lw=1)
ax[1].set(xscale='log', xticks=dims, xticklabels=dims, xlabel='dimension $d$', ylabel='mean z-score over 10 seeds',
          title='are the error bars honest?'); ax[1].legend(fontsize=7, ncol=2)
for a in ax: a.xaxis.set_minor_locator(plt.NullLocator())
plt.tight_layout(); plt.show()
""")
md(r"""
The grey band is where an honest mean z-score of 10 runs falls 99.7% of the time.

$\Delta F$ is a ratio of two sums over the same samples, so a missing large weight hurts the numerator and the
denominator alike. Its z-scores stay in the band at every $d$, for both samplers. $\ln Z$ is not a ratio. The pure
flow's $\ln\hat Z$ comes out low by 1.3–2$\sigma$ on average at every $d$, outside the band. That is the infinite
variance from Step 5, now visible without a grid. The mixture keeps $\ln Z$ inside the band, but it drifts low as
$d$ grows, and its ESS halves by $d = 16$, because a broad Gaussian in many dimensions rarely lands anywhere
useful. At $d = 16$ the pure flow's sample ESS is *higher* than the mixture's. It looks better precisely because it
never sees the large weights.

Keeping importance sampling honest in high dimension is the real difficulty of Boltzmann generators, and it is
why Noé et al. spend so much effort on the flow's architecture.
""")

# ---------------------------------------------------------------- summary
md("## Summary of checks")
code(r"""
for name, ok in CHECKS: print(f"{'PASS' if ok else 'FAIL'}  {name}")
print(f"\n{sum(ok for _, ok in CHECKS)}/{len(CHECKS)} passed   (notebook run time {time.time() - T_START:.0f} s)")
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
ExecutePreprocessor(timeout=1800, kernel_name='python3').preprocess(nb, {'metadata': {'path': str(HERE)}})
nbf.write(nb, HERE / 'Boltzmann_Generator.ipynb')
print('wrote Boltzmann_Generator.ipynb')
