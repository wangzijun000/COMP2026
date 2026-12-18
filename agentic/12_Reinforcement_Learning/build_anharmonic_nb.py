"""Write and execute Anharmonic_Trap_Dragging.ipynb, the portfolio extension of the trap-dragging session.

Heavy results (open-loop optima on the grid, REINFORCE runs) are cached in ext_results/; delete a file to recompute it.
"""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor
from pathlib import Path

HERE = Path(__file__).parent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Dragging the Bead Through a Non-Harmonic Trap

*Portfolio extension of `Optimal_Trap_Dragging.ipynb`. Plan and predictions: `Anharmonic_Plan.md`, written before any
of this code ran.*

The seed session dragged a bead through a **harmonic** trap. There everything is linear and Gaussian, so the optimal
protocol has a closed form (Schmiedl–Seifert: jump, ramp, jump), and every RL result could be graded against an exact
answer. After the talk, the natural question was what happens for **other potentials**. Real optical traps are
harmonic only near their centre.

Same MDP as the seed: $N=20$ held values over $t_f=2$, a forced final jump to $\Delta\lambda=5$, reward $-w_k$. The trap
only translates, $U(x-\lambda)$, so $\Delta F=0$ still holds and all the work is dissipated. Two families, each
containing the seed as a limit:

| family | $U(y)$, $y=x-\lambda$ | force | harmonic limit |
|---|---|---|---|
| stiff | $\tfrac12y^2+\tfrac14\alpha y^4$ | $-y-\alpha y^3$ | $\alpha=0$ |
| soft (saturating) | $s^2\ln\cosh(y/s)$ | $-s\tanh(y/s)$, at most $s$ | $s\to\infty$ |

The soft trap behaves like a real optical trap: its restoring force is linear near the centre and saturates far from it.

**What changes.** The bead's distribution is no longer Gaussian, so the mean no longer obeys a closed linear equation,
and there is no closed form. The answer key becomes numerical. It is the Fokker–Planck equation on a grid, and it
stays differentiable, so the optimal protocol follows from gradient descent. The RL agent has never used any of the
harmonic structure. It only ever saw work samples, so it should not care.
""")

code(r"""
import numpy as np, matplotlib.pyplot as plt, time, torch
from pathlib import Path
import trap, anharmonic as an

N, TF, DL = 20, 2.0, 5.0
DT = TF / N
C_INK, C_LIN = '#222222', '#8a8a85'
STIFF = {0.1: '#86b6ef', 0.3: '#2a78d6', 1.0: '#104281'}
SOFT = {4.0: '#8fd9bd', 2.0: '#1baf7a', 1.0: '#0b6e4f'}
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'lines.linewidth': 1.6, 'legend.frameon': False})
CACHE = Path('ext_results')

CHECKS = []
def check(name, ok, detail=''):
    CHECKS.append((name, bool(ok)))
    print(f"CHECK {name}: {'PASS' if ok else 'FAIL'}   {detail}")

def stairs(ax, u, dl=DL, **kw):
    n = len(u); edges = np.concatenate([[-0.25], TF / n * np.arange(n + 1), [TF + 0.25]])
    ax.stairs(np.concatenate([[0.0], u, [dl]]), edges, baseline=None, **kw)

u_harm, W_harm = trap.open_loop_optimum(N, TF, DL)
u_lin = trap.linear_ramp(N, DL)
POTS = [an.Potential('quartic', a) for a in STIFF] + [an.Potential('soft', s) for s in SOFT]
""")

# ---------------------------------------------------------------- 1. answer key
md(r"""
## 1. The answer key: Fokker–Planck on a grid

On a fixed lab-frame grid of spacing $h$, the Fokker–Planck equation becomes a master equation between neighbouring
cells, with Scharfetter–Gummel rates $r(i\to i\pm1)=B(U_{i\pm1}-U_i)/h^2$, where $B(z)=z/(e^z-1)$. These rates obey
detailed balance with $e^{-U}$ exactly, and they stay bounded where the force is large, which matters in the stiff
trap. Holding the trap for $\Delta t$ multiplies the density by $e^{Q\Delta t}$. A jump changes $U$ at fixed $x$, so its
mean work is a plain sum over the same grid. The map $u\mapsto\langle W\rangle$ is then a composition of matrix
exponentials and sums, differentiable end to end in torch.

What the RL agent sees is a different object: Langevin trajectories (Leimkuhler–Matthews steps, $\Delta t/20$ per
step, smaller in the stiff trap). The two have to agree.
""")

code(r"""
g0 = an.Grid(an.Potential('quartic', 0.0))
check('grid stationary state: Q p_eq = 0 (1e-12)', float((g0.generator(1.3) @ g0.p_eq(1.3)).abs().max()) < 1e-12)
errs = []
for h in [0.1, 0.05, 0.025]:
    g = an.Grid(an.Potential('quartic', 0.0), h=h)
    errs.append(an.grid_work(u_harm, g, N, TF) - W_harm)
    print(f'h = {h:5.3f}: grid <W>(u*) - exact = {errs[-1]:+.2e}')
check('harmonic limit: grid <W> converges to the exact <W> as h^2 (error ratio 4 +- 0.2)',
      abs(errs[0] / errs[1] - 4) < 0.2 and abs(errs[1] / errs[2] - 4) < 0.2, f'ratios {errs[0]/errs[1]:.2f}, {errs[1]/errs[2]:.2f}')
check('harmonic limit: at h = 0.05 the grid matches the exact <W> of u* and of the ramp (2e-3)',
      abs(errs[1]) < 2e-3 and abs(an.grid_work(u_lin, g0, N, TF) - trap.mean_work(u_lin, N, TF, DL)) < 2e-3)
""")

md(r"""
The grid error falls as $h^2$, and at $h=0.05$ (used below) it is about $10^{-3}$ in the harmonic case. Next, the
optimizer. Started from a perturbed protocol in the harmonic trap, it has to return the seed's $u^*$.
""")

code(r"""
t0 = time.time()
u0_opt, W0_opt, _ = an.optimal_protocol(g0, N, TF, u_harm + 0.2 * np.sin(np.arange(N)))
check('harmonic limit: L-BFGS on the grid returns the exact u* (max |du| < 0.01)', np.abs(u0_opt - u_harm).max() < 0.01,
      f'max |du| = {np.abs(u0_opt - u_harm).max():.1e}, {time.time() - t0:.0f} s')
""")

# ---------------------------------------------------------------- 2. optimal protocols
md(r"""
## 2. Optimal protocols in stiff and soft traps

For each trap, minimize the grid $\langle W\rangle$ over the 20 held values, starting from the harmonic $u^*$. The results
are cached; the sweep takes a few minutes.
""")

code(r"""
def optimum(pot):
    def run():
        g = an.Grid(pot)
        u, W, res = an.optimal_protocol(g, N, TF, u_harm)
        return dict(u=u, W=W, W_harmu=an.grid_work(u_harm, g, N, TF), W_lin=an.grid_work(u_lin, g, N, TF),
                    m=an.lag_profile(u, g, N, TF), nit=res.nit, n=g.n)
    f = CACHE / f'opt_{pot.kind}_{pot.p:g}.npz'
    if not f.exists():
        np.savez(f, **run())
    return {k: (v.item() if v.ndim == 0 else v) for k, v in np.load(f).items()}

OPT = {repr(p): optimum(p) for p in POTS}
print('trap              W*      m_f     first held   last held   W(harmonic u*)   W(constant speed)')
print(f'harmonic       {W_harm:7.4f}   2.500     {u_harm[0]:.3f}       {u_harm[-1]:.3f}        —              {trap.mean_work(u_lin, N, TF, DL):.4f}')
for p in POTS:
    o = OPT[repr(p)]
    name = f'stiff a = {p.p:g}' if p.kind == 'quartic' else f'soft  s = {p.p:g}'
    print(f'{name:13s}  {o["W"]:7.4f}   {o["m"][-1]:.3f}     {o["u"][0]:.3f}       {o["u"][-1]:.3f}       {o["W_harmu"]:7.4f}          {o["W_lin"]:.4f}')

Ws = [OPT[repr(an.Potential('quartic', a))]['W'] for a in STIFF]
check('stiff traps cost more, and more with alpha (prediction)', W_harm < Ws[0] < Ws[1] < Ws[2], np.round(Ws, 3))
Ws = [OPT[repr(an.Potential('soft', s))]['W'] for s in SOFT]
check('soft traps cost less, and less as s falls (prediction)', W_harm > Ws[0] > Ws[1] > Ws[2], np.round(Ws, 3))
mf = [OPT[repr(p)]['m'][-1] for p in POTS]
check('stiff traps drag the bead further (m_f > 2.5), soft traps leave it further back (m_f < 2.5) (prediction)',
      all(m > 2.5 for m in mf[:3]) and all(m < 2.5 for m in mf[3:]), np.round(mf, 3))
check('both jumps survive in every trap: first held value and final jump both > 0.5 (prediction)',
      all(OPT[repr(p)]['u'][0] > 0.5 and DL - OPT[repr(p)]['u'][-1] > 0.5 for p in POTS))
""")

md(r"""
**One prediction check failed as written.** At $\alpha=1$ the final jump is $0.46$, below the $0.5$ I wrote down. Is the jump
shrinking toward zero, or just smaller? A held value is the protocol at the middle of its interval, so the jump seen at
finite $N$ carries an offset of half a ramp step, of order $1/N$. Doubling $N$ and extrapolating, $J_\infty\approx2J_{40}-J_{20}$,
removes it. In the harmonic trap this recipe has to return the exact continuum jump, $\Delta\lambda-c(t_f+1)=1.25$. This is
a follow-up test, chosen after the failure, and it is labelled that way.
""")

code(r"""
def optimum_N(pot, Nn):
    f = CACHE / f'opt_{pot.kind}_{pot.p:g}_N{Nn}.npz'
    if not f.exists():
        o = OPT[repr(pot)]
        u0 = np.interp((np.arange(Nn) + 0.5) / Nn * TF, (np.arange(N) + 0.5) / N * TF, o['u'])
        g = an.Grid(pot); u, W, res = an.optimal_protocol(g, Nn, TF, u0)
        np.savez(f, u=u, W=W, m=an.lag_profile(u, g, Nn, TF), nit=res.nit)
    return {k: (v.item() if v.ndim == 0 else v) for k, v in np.load(f).items()}

J20, J40 = DL - u_harm[-1], DL - trap.open_loop_optimum(40, TF, DL)[0][-1]
print(f'harmonic       final jump N=20 {J20:.3f}   N=40 {J40:.3f}   extrapolated {2 * J40 - J20:.3f}   (continuum 1.250)')
check('follow-up: the extrapolation recipe returns the harmonic continuum jump 1.25 (1e-2)', abs(2 * J40 - J20 - 1.25) < 1e-2)
Jinf = []
for a in [0.3, 1.0]:
    p = an.Potential('quartic', a); o20, o40 = OPT[repr(p)], optimum_N(p, 40)
    j20, j40 = DL - o20['u'][-1], DL - o40['u'][-1]; Jinf.append(2 * j40 - j20)
    print(f'stiff a = {a:<4g}  final jump N=20 {j20:.3f}   N=40 {j40:.3f}   extrapolated {Jinf[-1]:.3f}'
          f'     W*: N=20 {o20["W"]:.4f}, N=40 {o40["W"]:.4f}')
check('follow-up: the final jump persists as N doubles (extrapolated jump > 0.2 at alpha = 0.3 and 1)', min(Jinf) > 0.2,
      np.round(Jinf, 3))
""")

md(r"""
The jump survives. It shrinks with stiffness, to about $0.5$ at $\alpha=0.3$ and $0.3$ at $\alpha=1$, against $1.25$ in the
harmonic trap, and my threshold of $0.5$ was simply too generous for the stiffest trap. A second thing shows up here:
the $N=20$ optimum is further from its continuum limit in stiff traps ($0.11\,k_BT$ between $N=20$ and $40$ at
$\alpha=1$, against $0.002$ in the harmonic trap). All results below are for the $N=20$ MDP that the agent plays.
""")

md(r"""
Two checks on these optima, in the two most non-harmonic traps used for RL below. Halving the grid spacing must barely
move $\langle W\rangle$, and the Langevin simulator the agent learns from must agree with the grid within its error bar.
""")

code(r"""
rng = np.random.default_rng(7)
for p in [an.Potential('quartic', 0.3), an.Potential('soft', 1.0)]:
    o = OPT[repr(p)]
    W_fine = an.grid_work(o['u'], an.Grid(p, h=0.025), N, TF)
    check(f'{p.label}: grid <W> of the optimum changes by < 0.01 when h is halved', abs(W_fine - o['W']) < 0.01,
          f'{o["W"]:.4f} -> {W_fine:.4f}')
    w, *_ = an.run_episodes(lambda k, x, lam: o['u'][k], 200_000, N, TF, DL, p, rng)
    W = w.sum(1); err = W.std() / np.sqrt(len(W))
    check(f'{p.label}: Langevin <W> of the optimum agrees with the fine grid (3 sigma)', abs(W.mean() - W_fine) < 3 * err,
          f'{W.mean():.4f} +- {err:.4f} vs {W_fine:.4f}, {an.default_sub(p)} Langevin steps per interval')
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
t_m = DT * np.arange(N + 1)
for j, (fam, cols, title) in enumerate([('quartic', STIFF, r'stiff: $U=\frac{1}{2}y^2+\frac{1}{4}\alpha y^4$'),
                                         ('soft', SOFT, r'soft: $U=s^2\ln\cosh(y/s)$')]):
    stairs(ax[j], u_harm, color=C_INK, lw=2, label='harmonic (seed)')
    for p, col in cols.items():
        o = OPT[repr(an.Potential(fam, p))]
        lab = rf'$\alpha={p:g}$' if fam == 'quartic' else rf'$s={p:g}$'
        stairs(ax[j], o['u'], color=col, lw=1.8, label=lab)
        ax[j].plot(t_m, o['m'], color=col, ls='--', lw=1.1)
    m_h = np.zeros(N + 1); a = trap.ou_a(N, TF)
    for k in range(N): m_h[k + 1] = a * m_h[k] + (1 - a) * u_harm[k]
    ax[j].plot(t_m, m_h, color=C_INK, ls='--', lw=1.1)
    ax[j].set_title(title, fontsize=11); ax[j].set_xlabel('$t$')
    ax[j].legend(loc='upper left', fontsize=9)
ax[0].set_ylabel(r'trap $\lambda$ (steps), mean bead $\langle x\rangle$ (dashed)')
plt.tight_layout(); plt.show()
""")

md(r"""
Both jumps survive in every trap (the stiffest needed the follow-up above). Their sizes respond in opposite ways. A stiff trap pulls harder for
the same lag, so it needs a **smaller** first jump, and it drags the bead **further** before the final jump, because
leaving the bead far behind is expensive when the potential grows like $y^4$. A soft trap's final jump is cheap,
since its potential grows only linearly far out. So it leaves the bead further back and drags it more slowly.
""")

# ---------------------------------------------------------------- 3. mean field
md(r"""
## 3. How far the harmonic intuition carries

**The mean-field estimate** (written before running). Exactly, $d\langle x\rangle/dt=\langle F\rangle$ and the power delivered by the
trap is $\dot m\,\dot\lambda$ in any potential. If the bead's distribution kept a fixed shape and simply moved, the drag would
cost $\int\dot m^2dt$ as in the seed, and the only potential-dependent cost would be the final jump. Then
$\langle W\rangle\approx\min_{m_f}\big[m_f^2/t_f+U(\Delta\lambda-m_f)\big]$, with the bead moving at constant speed in between.
""")

code(r"""
from scipy.optimize import minimize_scalar
print('trap             W* (grid)   mean-field   difference   m_f grid   m_f mean-field   bead speed: early -> late')
MF = {}
for p in POTS:
    o = OPT[repr(p)]
    r = minimize_scalar(lambda m: m * m / TF + p.U(np.array(DL - m)), bounds=(0, DL), method='bounded')
    MF[repr(p)] = (r.fun, r.x)
    v = np.diff(o['m']) / DT
    name = f'stiff a = {p.p:g}' if p.kind == 'quartic' else f'soft  s = {p.p:g}'
    print(f'{name:13s}    {o["W"]:7.4f}     {r.fun:7.4f}     {o["W"] - r.fun:+.4f}      {o["m"][-1]:.3f}       {r.x:.3f}          {v[3]:.3f} -> {v[16]:.3f}')
d = [OPT[repr(p)]['W'] - MF[repr(p)][0] for p in POTS]
check('mean field underestimates in stiff traps and overestimates in soft ones (sign of the y^4 correction, Jensen)',
      all(x > 0 for x in d[:3]) and all(x < 0 for x in d[3:]), np.round(d, 3))
check('mean field gets m_f within 0.15 in every trap', all(abs(OPT[repr(p)]['m'][-1] - MF[repr(p)][1]) < 0.15 for p in POTS))
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={'width_ratios': [1.15, 1]})
tc = DT * (np.arange(N) + 0.5)
ax[0].axhline(DL / (TF + 2), color=C_INK, lw=2, label='harmonic (seed): constant 1.25')
for p in POTS:
    col = (STIFF if p.kind == 'quartic' else SOFT)[p.p]
    ax[0].plot(tc, np.diff(OPT[repr(p)]['m']) / DT, color=col, ls='-' if p.kind == 'quartic' else '--', label=p.label)
ax[0].set_xlabel('$t$'); ax[0].set_ylabel(r'mean bead speed $\dot m$')
ax[0].legend(fontsize=8, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.2))
ax[0].set_title('the bead speeds up during the ramp in non-harmonic traps', fontsize=10)
xs = np.arange(len(POTS) + 1)
names = ['harmonic'] + [p.label for p in POTS]
W_opt = [W_harm] + [OPT[repr(p)]['W'] for p in POTS]
W_h = [W_harm] + [OPT[repr(p)]['W_harmu'] for p in POTS]
W_l = [trap.mean_work(u_lin, N, TF, DL)] + [OPT[repr(p)]['W_lin'] for p in POTS]
W_mf = [DL ** 2 / (TF + 2)] + [MF[repr(p)][0] for p in POTS]
ax[1].plot(xs, W_l, 's', color=C_LIN, label='constant speed')
ax[1].plot(xs, W_h, 'o', mfc='white', color='#eb6834', mew=1.5, label='harmonic $u^*$ in this trap')
ax[1].plot(xs, W_opt, 'o', color=C_INK, label='optimum for this trap (grid)')
ax[1].plot(xs, W_mf, '_', color=C_INK, ms=14, mew=1.5, label='mean-field estimate')
ax[1].set_xticks(xs, names, fontsize=8); ax[1].set_ylabel(r'$\langle W\rangle$'); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
The mean-field estimate gets the direction of every effect right, and $m_f$ to within about 0.1. It misses the work
itself, with a sign that Jensen's inequality explains. The bead is a distribution of finite width, and averaging the
$y^4$ term over it adds work, while averaging the saturating $\ln\cosh$ subtracts it.

The second half of the prediction **failed**. In the seed the bead moves at exactly constant speed during the ramp.
In a non-harmonic trap it does not: it speeds up, by a few percent in the stiff traps (with most of the change in the
first and last few steps) and steadily in the soft ones, by about 20% at $s=1$. The fixed-shape assumption is what
breaks. The bead's distribution keeps changing shape as it is dragged, and the optimal protocol exploits that. The
protocol itself shows no overshoot at the ends at $N=20$, so the "extra structure" the plan expected shows up only in
the bead's speed.
""")

# ---------------------------------------------------------------- 4. wrong model
md(r"""
## 4. The cost of using the textbook protocol in the wrong trap

Suppose an experimentalist assumes the trap is harmonic and runs the seed's $u^*$. How much of the achievable saving
over constant speed does that capture?
""")

code(r"""
print('trap             saving available   captured by harmonic u*')
CAPT = {}
for p in POTS:
    o = OPT[repr(p)]
    CAPT[repr(p)] = (o['W_lin'] - o['W_harmu']) / (o['W_lin'] - o['W'])
    name = f'stiff a = {p.p:g}' if p.kind == 'quartic' else f'soft  s = {p.p:g}'
    print(f'{name:13s}       {o["W_lin"] - o["W"]:.4f}            {CAPT[repr(p)]:6.1%}')
check('the harmonic u* captures less than half of the saving in the stiff trap at alpha = 0.3',
      CAPT[repr(an.Potential('quartic', 0.3))] < 0.5, f'{CAPT[repr(an.Potential("quartic", 0.3))]:.1%}')
""")

md(r"""
In a mildly soft trap the textbook protocol is nearly optimal. In a stiff one it is close to useless. At
$\alpha=0.3$ it recovers only about a quarter of the saving that the right protocol gets, and at $\alpha=1$ it costs
**more** than dragging at constant speed. Its large first jump is exactly the wrong move when the restoring force grows
like $y^3$. This is the practical case for learning the protocol in the trap one actually has.
""")

# ---------------------------------------------------------------- 5. REINFORCE
md(r"""
## 5. REINFORCE in traps with no closed form

The same open-loop REINFORCE as the seed (Gaussian policy $\sigma=0.3$, reward-to-go, batch 1000, Adam, 3000 updates,
started from constant speed), now on the Langevin simulator of each trap. It is graded against the grid optimum.
Three seeds each, in the stiff trap at $\alpha=0.3$ and the soft trap at $s=1$, the two most non-harmonic traps where
training is still cheap.
""")

code(r"""
RL_POTS = [an.Potential('quartic', 0.3), an.Potential('soft', 1.0)]
RL = {}
for p in RL_POTS:
    runs = []
    for s in range(3):
        f = CACHE / f'rl_{p.kind}_{p.p:g}_s{s}.npz'
        if not f.exists():
            g = an.Grid(p)
            th, avg, curve = an.reinforce_open(u_lin, p, g, N, TF, DL, seed=s)
            np.savez(f, theta=th, avg=avg, curve=curve, W_avg=an.grid_work(avg, g, N, TF))
        runs.append({k: (v.item() if v.ndim == 0 else v) for k, v in np.load(f).items()})
    RL[repr(p)] = runs
    o = OPT[repr(p)]
    for s, r in enumerate(runs):
        frac = (o['W_lin'] - r['W_avg']) / (o['W_lin'] - o['W'])
        print(f'{p.label:12s} seed {s}: Polyak <W> = {r["W_avg"]:.4f} (optimum {o["W"]:.4f}),  {frac:.1%} of the saving,'
              f'  max |theta - u*| = {np.abs(r["avg"] - o["u"]).max():.3f}')
        check(f'REINFORCE in the {"stiff" if p.kind == "quartic" else "soft"} trap, seed {s}: >= 95% of the saving (prediction)',
              frac >= 0.95, f'{frac:.1%}')
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for p, col, ls in [(RL_POTS[0], STIFF[0.3], '-'), (RL_POTS[1], SOFT[1.0], '-')]:
    o = OPT[repr(p)]
    for s, r in enumerate(RL[repr(p)]):
        ax[0].plot(r['curve'][:, 0], r['curve'][:, 1] - o['W'], color=col, lw=1, alpha=0.85,
                   label=f'{p.label} (3 seeds)' if s == 0 else None)
        stairs(ax[1], r['avg'], color=col, lw=1, alpha=0.8, label=f'REINFORCE, {p.label}' if s == 0 else None)
    stairs(ax[1], o['u'], color=C_INK, lw=1.4, ls='--', label='grid optimum' if p is RL_POTS[0] else None)
    ax[0].axhline(o['W_harmu'] - o['W'], color=col, ls=':', lw=1)
ax[0].set_yscale('log'); ax[0].set_xlabel('policy-gradient update'); ax[0].set_ylabel(r'$\langle W\rangle-W^*$ (grid)')
ax[0].set_title('excess work of the current protocol; dotted: harmonic $u^*$ in that trap', fontsize=10)
ax[0].legend(fontsize=8)
ax[1].set_xlabel('$t$'); ax[1].set_ylabel(r'$\lambda$'); ax[1].legend(fontsize=8, loc='upper left')
ax[1].set_title('learned protocols (Polyak average) and the grid optimum', fontsize=10)
plt.tight_layout(); plt.show()
""")

md(r"""
REINFORCE does not know which trap it is in, and it does not need to. In both traps every seed recovers more than 98%
of the saving. In the stiff trap it passes the textbook protocol (dotted line) within the first 100 updates. The learned
protocols sit within 0.1 of the grid optimum in the stiff trap, and within 0.15–0.26 in the soft one. This is the
seed's shallow-landscape effect, stronger here because the whole saving available at $s=1$ is only $0.19\,k_BT$.
The cost is pinned down long before the protocol is.
""")

# ---------------------------------------------------------------- 6. feedback
md(r"""
## 6. Feedback: the optimal law by dynamic programming

So far the agent never looked at the bead. In the seed, the feedback agent measured $x$ before each move, and the
Bellman recursion gave its optimum exactly, because everything was linear and Gaussian: the value function was
quadratic and the optimal law linear, $\lambda_k=g_kx+h_k$. Neither holds in a non-harmonic trap. One identity still
does. Regroup the work of one episode:

$$W=\sum_{k=1}^{N}\big[U(x_{k-1}-\lambda_k)-U(x_k-\lambda_k)\big]+U(x_N-\Delta\lambda)-U(x_0).$$

The previous trap position has dropped out, so the decision at step $k$ needs only $x_{k-1}$, in any translated trap.
That explains the seed's $b_k=0$ without the quadratic algebra. It also means the optimal feedback law is a
**one-dimensional dynamic program**:

$$\Phi_N(x)=U(x-\Delta\lambda),\qquad \Phi_{k-1}(x)=\min_u\Big\{U(x-u)+\mathbb E\big[-U(x'-u)+\Phi_k(x')\,\big|\,x,u\big]\Big\},$$

with $W_{\rm fb}=\mathbb E_{\rm eq}[\Phi_0(x_0)-U(x_0)]$.

**On the grid.** The trap only translates, so one transition matrix $T=e^{Q\Delta t}$ in the trap's frame (the same
Scharfetter–Gummel generator as §1) serves every trap position. Bead and trap positions share one lattice of spacing
$h$, every expectation is a matrix product, and the minimum over $u$ is exact among lattice positions. A forward
evaluator propagates the bead's density under any feedback law. It plays an off-lattice $u$ as a mixture of its two
lattice neighbours, which makes it exact for that randomized policy. So a linear law can never beat the DP on the grid,
by construction, and that inequality is checked below rather than assumed.
""")

code(r"""
FG = lambda p, tf=TF, h=0.05: an.FeedbackGrid(p, N, tf, DL, h=h)
def W_fb(p, tf=TF, h=0.05):
    return FG(p, tf, h).solve()
def W_fb_extrap(p, tf=TF):
    # two spacings, extrapolated as h^2
    a, b = W_fb(p, tf, 0.05), W_fb(p, tf, 0.025)
    return b + (b - a) / 3, a, b

H = an.Potential('quartic', 0)
Wx, Wa, Wb = W_fb_extrap(H)
print(f'harmonic, t_f = 2: DP {Wa:.5f} (h = 0.05), {Wb:.5f} (h = 0.025), extrapolated {Wx:.5f};  seed Bellman 5.46970')
check('harmonic limit: the DP, extrapolated in h, reproduces the seed Bellman value 5.46970 (1e-3)',
      abs(Wx - 5.46970) < 1e-3, f'{Wx:.5f}')
W8 = W_fb_extrap(H, 8.0)[0]
check('harmonic limit: at t_f = 8 the DP reproduces the seed value -1.035 (2e-3)', abs(W8 + 1.035) < 2e-3, f'{W8:.4f}')
W_relax = -(N + 1) / 2 + (DL ** 2 + 1) / (2 * (N + 1)) + sum(1 / k for k in range(1, N + 1)) / 2
Winf_h = W_fb_extrap(H, 400.0)[0]
check('harmonic limit: fully relaxed (t_f = 400) the DP matches the closed form (2e-3)', abs(Winf_h - W_relax) < 2e-3,
      f'{Winf_h:.4f} vs {W_relax:.4f}')
fh = FG(H); fh.solve()
W_eval = float(fh.evaluate(fh.dp_law(refined=False)).detach())
check('the forward evaluator reproduces the DP value of the DP policy (1e-8)', abs(W_eval - fh.W) < 1e-8,
      f'{W_eval:.10f} vs {fh.W:.10f}')
m_h = an.lag_profile(u_harm, an.Grid(H), N, TF)[:-1]
ce_h = np.abs([np.interp(m_h[k], fh.x, fh.u[k]) - u_harm[k] for k in range(N)]).max()
check('harmonic limit: certainty equivalence on the grid, feedback law at the mean open-loop path = u* (0.01)',
      ce_h < 0.01, f'{ce_h:.1e}')
""")

md(r"""
Now every trap. For each one: the open-loop optimum from §2, the optimal feedback $W_{\rm fb}$, the **value of
information** $W^*_N-W_{\rm fb}$ (what measuring the bead is worth), the best linear law $\lambda_k=g_kx+c_k$ found by
L-BFGS on the exact evaluator, and the certainty-equivalence gap: how far the feedback law, evaluated at the mean
open-loop path, lands from the open-loop optimum. All on the grid at $h=0.05$.
""")

code(r"""
def U_eq(p):
    y = np.linspace(-40, 40, 400_001); U = p.U(y); e = np.exp(-(U - U.min()))
    return float((e * U).sum() / e.sum())

FB = {}
for p in [H] + POTS:
    f = CACHE / f'fb_{p.kind}_{p.p:g}.npz'
    if not f.exists():
        fg = FG(p); W = fg.solve()
        g, c, W_lin_fb, _ = fg.best_linear()
        np.savez(f, W=W, W_fine=W_fb(p, h=0.025), x=fg.x, u=fg.u, g=g, c=c, W_lin_fb=W_lin_fb)
    FB[repr(p)] = {k: (v.item() if v.ndim == 0 else v) for k, v in np.load(f).items()}
W_open = {repr(H): an.grid_work(u_harm, an.Grid(H), N, TF)}
W_open.update({repr(p): OPT[repr(p)]['W'] for p in POTS})

print(f"{'trap':10s} {'<U>_eq':>7s} {'open loop':>10s} {'feedback':>9s} {'value of info':>14s} {'best linear':>12s} "
      f"{'% of gain':>9s} {'CE gap':>7s}")
VOI, FRAC, CE = {}, {}, {}
for p in [H] + POTS:
    r, Wo = FB[repr(p)], W_open[repr(p)]
    VOI[repr(p)] = Wo - r['W']
    FRAC[repr(p)] = (Wo - r['W_lin_fb']) / (Wo - r['W'])
    if p.harmonic:
        CE[repr(p)] = ce_h
    else:
        o = OPT[repr(p)]; m = an.lag_profile(o['u'], an.Grid(p), N, TF)[:-1]
        CE[repr(p)] = np.abs([np.interp(m[k], r['x'], r['u'][k]) - o['u'][k] for k in range(N)]).max()
    print(f"{('harmonic' if p.harmonic else p.label.strip('$')):10s} {U_eq(p):7.3f} {Wo:10.4f} {r['W']:9.4f} "
          f"{VOI[repr(p)]:14.4f} {r['W_lin_fb']:12.4f} {FRAC[repr(p)]:9.1%} {CE[repr(p)]:7.3f}")
print()
for p in POTS:
    r = FB[repr(p)]
    check(f'{p.label}: W_fb changes by < 0.01 when h is halved', abs(r['W_fine'] - r['W']) < 0.01,
          f"{r['W']:.4f} -> {r['W_fine']:.4f}")
check('feedback never does worse than the open-loop optimum (every trap)',
      all(FB[repr(p)]['W'] < W_open[repr(p)] for p in [H] + POTS))
check('the best linear law never beats the DP (exact on the grid, every trap)',
      all(FB[repr(p)]['W_lin_fb'] >= FB[repr(p)]['W'] - 1e-9 for p in [H] + POTS))
stiff = [VOI[repr(p)] for p in POTS if p.kind == 'quartic']; soft = [VOI[repr(p)] for p in POTS if p.kind == 'soft']
check('value of information ordered stiff < harmonic < soft, like <U>_eq (prediction)',
      max(stiff) < VOI[repr(H)] < min(soft), f'stiff {np.round(stiff, 3)}, harmonic {VOI[repr(H)]:.3f}, soft {np.round(soft, 3)}')
check('best linear feedback captures >= 90% of the feedback gain in every trap (prediction)',
      min(FRAC.values()) >= 0.9, f'min {min(FRAC.values()):.1%}')
check('certainty equivalence breaks: gap > 0.05 at alpha = 1 and at s = 1 (prediction)',
      CE[repr(an.Potential('quartic', 1.0))] > 0.05 and CE[repr(an.Potential('soft', 1.0))] > 0.05)
""")

code(r"""
# follow-up to the convergence check at alpha = 1: halve h once more
p1 = an.Potential('quartic', 1.0); r1 = FB[repr(p1)]
W3 = W_fb(p1, h=0.0125)
ratio = (r1['W'] - r1['W_fine']) / (r1['W_fine'] - W3)
voi_fine = an.grid_work(OPT[repr(p1)]['u'], an.Grid(p1, h=0.025), N, TF) - r1['W_fine']
print(f"alpha = 1: W_fb = {r1['W']:.4f}, {r1['W_fine']:.4f}, {W3:.4f} at h = 0.05, 0.025, 0.0125;  "
      f"extrapolated {W3 + (W3 - r1['W_fine']) / 3:.4f}")
check('follow-up: at alpha = 1 the DP converges as h^2 (ratio of successive differences 4 +- 0.5)', abs(ratio - 4) < 0.5,
      f'{ratio:.3f}')
check('follow-up: at alpha = 1 the value of information moves by < 1% from h = 0.05 to h = 0.025',
      abs(voi_fine / VOI[repr(p1)] - 1) < 0.01, f'{VOI[repr(p1)]:.4f} -> {voi_fine:.4f}')
""")

md(r"""
**Measuring the bead is worth most in the stiff trap, and my prediction had that backwards.** The value of
information is 0.78 in the harmonic trap and 1.35 at $s=1$, but 2.04 at $\alpha=0.3$ and 3.53 at $\alpha=1$. With feedback,
the stiff trap at $\alpha=1$ costs 5.83 instead of 9.36, less than the harmonic trap's open-loop optimum (6.25).

The prediction came from the fully relaxed limit, where each measurement lets the trap recover about
$\langle U\rangle_{\rm eq}$, and that is smaller in a stiff trap. The limit itself is tested below and holds. At $t_f=2$
the protocol is far from relaxed, and feedback buys something else there. An open-loop protocol does not know where the
bead is, so it pays $U$ averaged over the bead's spread. In a stiff trap that average is dominated by the $y^4$ tail,
the same Jensen effect that made the mean-field estimate of §3 too low. Feedback places the trap relative to the bead it
has just measured, and most of that penalty goes away. Only the soft half of the ordering holds.

Two more results in the table. The best linear law keeps 98.7–99.7% of the gain, so the curvature of the optimal law
(figure below) costs little. Certainty equivalence, exact in the harmonic trap, fails in every other one: the feedback
law evaluated at the mean open-loop path misses the open-loop optimum by 0.14 to 1.33.

One check failed that is not a prediction. At $\alpha=1$, halving $h$ moves $W_{\rm fb}$ by 0.014, more than the 0.01 I
allowed. The cell above halves it once more. The differences shrink by a factor of 4.00, which is the expected $h^2$
error, and the value of information moves by 0.1%. The stiffest trap needs a finer grid for its absolute number, and no
conclusion depends on it.
""")

code(r"""
# Langevin simulation of the DP law, graded against the grid extrapolated in h. The soft trap needs 160 substeps
# here; at 20 the simulator reads about 0.025 high. Noise is redrawn at each decision (see run_episodes).
rng = np.random.default_rng(2026)
for p, sub in [(an.Potential('quartic', 0.3), None), (an.Potential('quartic', 1.0), None), (an.Potential('soft', 1.0), 160)]:
    fg = FG(p); fg.solve(); law = fg.dp_law()
    ws = np.concatenate([an.run_episodes(lambda k, x, lam: law(k, x), 100_000, N, TF, DL, p, rng, sub=sub,
                                         restart_noise=True)[0].sum(1) for _ in range(2)])
    r = FB[repr(p)]; W_ref = r['W_fine'] + (r['W_fine'] - r['W']) / 3
    err = ws.std() / np.sqrt(len(ws))
    check(f'{p.label}: Langevin simulation of the DP law agrees with the grid (3 sigma)', abs(ws.mean() - W_ref) < 3 * err,
          f'{ws.mean():.4f} +- {err:.4f} vs {W_ref:.4f};  P(W < 0) = {np.mean(ws < 0):.3f}')
""")

code(r"""
# FIG: ext_fb_laws
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
panels = [(H, ['#c4c4c0', '#8a8a85', C_INK]), (an.Potential('quartic', 1.0), list(STIFF.values())),
          (an.Potential('soft', 1.0), list(SOFT.values()))]
for a, (p, cols) in zip(ax, panels):
    fg = FG(p); fg.solve()
    _, ps = fg.evaluate(fg.dp_law(refined=False), return_p=True)
    r = FB[repr(p)]
    for k, col in zip((0, 9, 19), cols):
        pk = ps[k].detach().numpy(); keep = pk > 1e-3 * pk.max()
        xs = fg.x[keep]
        a.plot(xs, fg.u[k][keep] - xs, color=col, label=f'decision {k + 1}')
        a.plot(xs, r['g'][k] * xs + r['c'][k] - xs, color=col, ls='--', lw=1)
    a.set_title(('harmonic' if p.harmonic else p.label) + ': optimal law (solid), best linear (dashed)', fontsize=10)
    a.set_xlabel('bead position $x$ when measured')
ax[0].set_ylabel(r'trap placed ahead of the bead, $\lambda-x$'); ax[0].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
Each curve covers the range where the bead actually is at that decision. In the harmonic trap the law is exactly
linear, and the dashed best linear law lies on top of it. In the stiff trap it bends: a bead found far ahead gets the
trap placed only a little in front of it, because a large displacement costs $y^4$. In the soft trap, the trap goes
almost a fixed distance ahead of the bead wherever the bead is ($g_k\approx0.97$): the force is nearly saturated at that
distance, so the trap just tows the bead at the maximum force. The curvature is real, but over the range the bead
visits a straight line follows it closely, and the best linear law keeps at least 98.7% of the gain in every trap.

At $\alpha=1$ the law **jumps** where the bead sits on the target, $x=\Delta\lambda$. There, putting the trap exactly on the
bead is a local maximum of the cost. Expanding one interval's cost at the last decision for a short interval and a
small offset $d$ of the trap from the bead gives $\Delta t\,[U'(d)^2-U''(d)+U''(0)]=\Delta t\,(1-3\alpha)\,d^2+O(d^4)$. For
$\alpha>1/3$ the controller places the trap a little ahead of the bead or a little behind it, and at $x=\Delta\lambda$ the two
choices tie. The cell below checks this on the grid.
""")

code(r"""
# the last decision's cost as a function of the trap's offset d, with the bead on the target
for a_ in (0.3, 1.0):
    p_ = an.Potential('quartic', a_); fg_ = FG(p_); fg_.solve()
    C_ = fg_.T.T @ fg_._extend(fg_.Phi[N])
    i_ = np.argmin(abs(fg_.x - DL)); js_ = np.arange(i_ - 20, i_ + 21); m_ = i_ - js_ + fg_.M
    cost_ = p_.U(fg_.x[i_] - fg_.x[js_]) - fg_.a[m_] + C_[m_, js_]
    d_ = fg_.x[js_] - fg_.x[i_]; dmin = abs(d_[np.argmin(cost_)])
    print(f'alpha = {a_}: cost(d) - cost(0) at d = 0.25, 0.5, 1: {np.round(cost_[[25, 30, 40]] - cost_[20], 4)};  minimum at |d| = {dmin:.2f}')
    if a_ == 0.3: d03 = dmin
    else: d1 = dmin
check('explanation: with the bead on the target, the last decision puts the trap on it at alpha = 0.3 and off it '
      '(|d| > 0.2) at alpha = 1, as the sign of 1 - 3 alpha says', d03 < 1e-9 and d1 > 0.2, f'|d| = {d03:.2f}, {d1:.2f}')
""")

code(r"""
from scipy.optimize import brentq
ENG = [H, an.Potential('quartic', 0.3), an.Potential('quartic', 1.0), an.Potential('soft', 2.0), an.Potential('soft', 1.0)]
tfs = np.geomspace(0.5, 32, 13)
SCAN, TZ, WINF = {}, {}, {}
print(f"{'trap':10s} {'zero at t_f':>11s} {'W_inf':>8s} {'predicted':>10s} {'off by':>7s}")
for p in ENG:
    SCAN[repr(p)] = np.array([W_fb(p, t) for t in tfs])
    TZ[repr(p)] = brentq(lambda t: W_fb(p, t), 0.5, 40, xtol=1e-3)
    WINF[repr(p)] = W_fb_extrap(p, 400.0)[0]
    pred = W_relax - (N + 1) * (U_eq(p) - 0.5)
    print(f"{('harmonic' if p.harmonic else p.label.strip('$')):10s} {TZ[repr(p)]:11.2f} {WINF[repr(p)]:8.3f} {pred:10.3f} "
          f"{abs(WINF[repr(p)] / pred - 1):7.1%}")
check('harmonic limit: W_fb crosses zero at t_f = 6.54, as in the seed (0.01)', abs(TZ[repr(H)] - 6.54) < 0.01,
      f'{TZ[repr(H)]:.3f}')
check('information engine: W_fb crosses zero earlier in soft traps and later in stiff ones than at 6.54 (prediction)',
      all((TZ[repr(p)] < TZ[repr(H)]) == (p.kind == 'soft') for p in ENG[1:]),
      ', '.join(f"{p.label.strip('$')}: {TZ[repr(p)]:.2f}" for p in ENG[1:]))
check('fully relaxed limit within 10% of -8.08 - 21(<U>_eq - 1/2) in every trap (prediction)',
      all(abs(WINF[repr(p)] / (W_relax - (N + 1) * (U_eq(p) - 0.5)) - 1) < 0.10 for p in ENG))
""")

code(r"""
# FIG: ext_fb_engine
fig, ax = plt.subplots(1, 2, figsize=(12.5, 3.9))
col = lambda p: C_INK if p.harmonic else (STIFF if p.kind == 'quartic' else SOFT)[p.p]
for p in [H] + POTS:
    ax[0].scatter(U_eq(p), VOI[repr(p)], color=col(p), s=40, zorder=3)
    ax[0].annotate('harmonic' if p.harmonic else p.label, (U_eq(p), VOI[repr(p)]), textcoords='offset points',
                   xytext=(-58, -4) if p.harmonic else (6, 4), fontsize=9)
ax[0].set_xlabel(r'$\langle U\rangle_{\rm eq}$, energy recovered per measurement when fully relaxed')
ax[0].set_ylabel(r'value of information $W^*_N-W_{\rm fb}$ at $t_f=2$')
ax[0].set_title('prediction: value of information grows with $\\langle U\\rangle_{\\rm eq}$', fontsize=10)
for p in ENG:
    ax[1].plot(tfs, SCAN[repr(p)], color=col(p), marker='o', ms=3, label='harmonic' if p.harmonic else p.label)
    ax[1].plot([TZ[repr(p)]], [0], marker='|', ms=12, color=col(p))
ax[1].axhline(0, color=C_LIN, lw=0.8); ax[1].set_xscale('log')
ax[1].set_xlabel('$t_f$'); ax[1].set_ylabel(r'$W_{\rm fb}$'); ax[1].legend(fontsize=8)
ax[1].set_title('information engine: optimal feedback work against duration', fontsize=10)
plt.tight_layout(); plt.show()
""")

md(r"""
Left: the value of information at $t_f=2$ against $\langle U\rangle_{\rm eq}$. The prediction was a rising line. The stiff
traps (blue) go the other way.

Right: the information engine. The fully relaxed limit holds within 9% in every trap: $-6.61$ at $\alpha=0.3$
(predicted $-6.31$), $-5.75$ at $\alpha=1$ ($-5.29$), $-9.10$ at $s=2$ ($-9.36$) and $-11.17$ at $s=1$ ($-12.14$). Where
the work turns negative, half the prediction failed. Soft traps cross zero earlier, as predicted (4.52 at $s=1$). Stiff
traps also cross earlier (4.85 at $\alpha=1$), where I predicted later. The crossing depends on how fast the engine
approaches its limit, not only on the limit. A stiff trap pulls a displaced bead back faster: averaged over the bead's
spread, its curvature $\langle U''\rangle$ is 1.60 at $\alpha=0.3$ and 2.40 at $\alpha=1$, against 1 in the harmonic trap. Each
measure-and-move cycle finishes sooner, so the stiff engine reaches its shallower limit early. The soft trap at $s=1$
relaxes more slowly ($\langle U''\rangle=0.5$), but its limit is so much deeper that it crosses first anyway.
""")

md(r"""
### The seed's feedback agent in a stiff trap

The seed's feedback REINFORCE, with a Gaussian policy of mean $g_kx+c_k$ ($\sigma=0.3$, batch 1000, Adam at 0.01,
6000 updates, Polyak average over the second half), started from the open-loop optimum, now on the Langevin simulator
of the stiff trap at $\alpha=0.3$. $\lambda_{\rm prev}$ is left out of its features, since the identity above shows the
decision does not need it. It is graded by the exact evaluator against the best linear law and the DP.
""")

code(r"""
p_rl = an.Potential('quartic', 0.3); fg_rl = FG(p_rl); r_fb = FB[repr(p_rl)]; Wo = W_open[repr(p_rl)]
RLFB = []
for s in range(3):
    f = CACHE / f'rlfb_quartic_0.3_s{s}.npz'
    if not f.exists():
        G0 = np.stack([np.zeros(N), OPT[repr(p_rl)]['u']], 1)
        G, avg, curve = an.reinforce_feedback(G0, p_rl, fg_rl, N, TF, DL, seed=s)
        At = torch.as_tensor(avg)
        np.savez(f, G=G, avg=avg, curve=curve, W_avg=float(fg_rl.evaluate(lambda k, x: At[k, 0] * x + At[k, 1]).detach()))
    RLFB.append({k: (v.item() if v.ndim == 0 else v) for k, v in np.load(f).items()})
for s, r in enumerate(RLFB):
    frac = (Wo - r['W_avg']) / (Wo - r_fb['W'])
    print(f"seed {s}: Polyak <W> = {r['W_avg']:.4f}  (best linear {r_fb['W_lin_fb']:.4f}, DP {r_fb['W']:.4f}),  "
          f"{frac:.1%} of the feedback gain,  max |g - g_best| = {np.abs(r['avg'][:, 0] - r_fb['g']).max():.3f}")
    check(f'feedback REINFORCE in the stiff trap, seed {s}: >= 95% of the feedback gain (prediction)', frac >= 0.95,
          f'{frac:.1%}')
""")

code(r"""
# FIG: ext_fb_rl
fig, ax = plt.subplots(figsize=(6.8, 3.8))
for s, r in enumerate(RLFB):
    ax.plot(r['curve'][:, 0], r['curve'][:, 1] - r_fb['W'], color=STIFF[0.3], lw=1, label='REINFORCE, 3 seeds' if s == 0 else None)
ax.axhline(r_fb['W_lin_fb'] - r_fb['W'], color=C_INK, ls='--', lw=1, label='best linear law')
ax.axhline(Wo - r_fb['W'], color=C_LIN, ls=':', lw=1, label='open-loop optimum (start)')
ax.set_yscale('log'); ax.set_xlabel('policy-gradient update'); ax.set_ylabel(r'$\langle W\rangle-W_{\rm fb}$ (grid)')
ax.set_title(r'feedback agent in the stiff trap ($\alpha=0.3$): excess over the optimal law', fontsize=10)
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
""")

md(r"""
Every seed captures 97.0–97.5% of the feedback gain, from work samples alone. Measured against the best linear law,
the most this agent can represent, that is about 98%, close to the seed's 98.7% in the harmonic trap. The learned gains
end within 0.03 of the best linear law's. Restricting the agent to linear laws costs a further 0.6%.
""")

# ---------------------------------------------------------------- verdict
md(r"""
## Verdict on the predictions

1. **The jumps survive in every trap: held, but my check failed as written.** At $\alpha=1$ the final jump is 0.46 at
   $N=20$, under the 0.5 I wrote down. Doubling $N$ shows that it persists, at about 0.3 in the continuum. The jump sizes
   move in opposite directions in the two families, as the mean-field picture says.
2. **Stiff traps cost more and drag the bead further; soft traps cost less and leave it behind: held**, in all six traps.
3. **The ramp is universal: failed.** The bead speeds up during the ramp in every non-harmonic trap. The fixed-shape
   assumption behind the prediction is wrong. The mean-field estimate still gets the sign of every effect and $m_f$
   right, and its error in $\langle W\rangle$ has the sign Jensen's inequality predicts.
4. **REINFORCE still works: held.** It reaches the grid optimum in traps where no closed form exists, and in the stiff
   trap it beats the textbook protocol by a wide margin.

Feedback (§6):

5. **Information is worth more in a soft trap than in a stiff one: half failed.** Soft traps gain more than the
   harmonic one, but stiff traps gain the most (3.53 at $\alpha=1$, against 0.78). I reasoned from the relaxed limit. At
   $t_f=2$ feedback mainly removes the cost of the bead's spread, which is largest where $U$ grows fastest.
6. **The engine crosses zero earlier in soft traps and later in stiff ones: half failed.** Stiff traps relax faster
   and cross earlier too.
7. **Fully relaxed limit within 10% of $-8.08-21(\langle U\rangle_{\rm eq}-\tfrac12)$: held** (2.7–8.7% off).
8. **Linear feedback keeps at least 90% of the gain: held** (98.7–99.7%), although the optimal law is visibly curved.
9. **Certainty equivalence breaks: held**, by 0.14 to 1.33.
10. **The seed's feedback agent still works in a stiff trap: held** (97.0–97.5% of the gain).

**Not done here:** a noisy measurement. In the harmonic trap the optimal filter is a Kalman filter. In a non-harmonic
trap the posterior is not Gaussian, and the dynamic program would have to run on a belief state.
""")

md("## Summary of checks")
code(r"""
for name, ok in CHECKS: print(f"{'PASS' if ok else 'FAIL'}  {name}")
print(f"\n{sum(ok for _, ok in CHECKS)}/{len(CHECKS)} passed")
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
ExecutePreprocessor(timeout=3600, kernel_name='python3').preprocess(nb, {'metadata': {'path': str(HERE)}})
nbf.write(nb, HERE / 'Anharmonic_Trap_Dragging.ipynb')
print('wrote Anharmonic_Trap_Dragging.ipynb')
