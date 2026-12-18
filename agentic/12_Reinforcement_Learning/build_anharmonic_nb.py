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

**Not done here:** the feedback problem. For any translated trap the decision still does not depend on $\lambda_{\rm prev}$,
so the optimal feedback policy is a one-dimensional dynamic program on the $x$ grid, and it is the natural next step.
It would show how much the best *linear* feedback policy, which is exact in the harmonic trap, loses when the trap is not
harmonic.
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
