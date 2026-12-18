"""Write and execute Quench_Snapshots.ipynb, the portfolio extension of the quantum Ising snapshots session.

Exact evolution takes seconds. The slow parts (adaptive quadrature of the L -> infinity rate function on fine
grids) are cached in ext_results/; delete a file to recompute it.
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
# Snapshots After a Quench

*Portfolio extension of `Quantum_Ising_Snapshots.ipynb`. Plan and predictions: `Extension_Plan.md`, written before any
of this code ran.*

The seed took $z$-basis snapshots of ground states. Here the state is not an eigenstate. Prepare the ground state at
$h_0$, switch the field suddenly to $h_1$, evolve exactly, and take snapshots of
$$\psi(t)=e^{-iH(h_1)t}\,\psi_0,\qquad H(h)=-\sum_{i=1}^{L}Z_iZ_{i+1}-h\sum_{i=1}^{L}X_i .$$
Exact evolution uses `expm_multiply` on the full $2^L$ space ($L\le14$).

Two questions:

- **A. PCA out of equilibrium.** Which of the seed's exact statements survive, and what changes?
- **B. A dynamical quantum phase transition read off snapshots.** From the cat state at $h_0=0$, the fraction of fully
  polarized snapshots is exactly the Loschmidt echo. Its rate function has cusps in the thermodynamic limit when the
  quench crosses $h_c=1$. What can $L\le14$ and $10^4$ shots show?

Section C, added later (2026-12-18, 06:50) as a follow-up computation, asks how many snapshots a larger chain would need.
""")

code(r"""
import numpy as np, matplotlib.pyplot as plt, time, warnings
from pathlib import Path
from scipy.linalg import expm
import tfim, quench as q

warnings.filterwarnings('ignore', category=__import__('scipy').integrate.IntegrationWarning)
CACHE = Path('ext_results'); CACHE.mkdir(exist_ok=True)

CHECKS = []
def check(name, ok, detail=''):
    CHECKS.append((name, bool(ok)))
    print(f"CHECK {name}: {'PASS' if ok else 'FAIL'}   {detail}")

def cached(name, fn):
    f = CACHE / f'{name}.npz'
    if not f.exists():
        np.savez(f, **fn())
    return {k: (v.item() if v.ndim == 0 else v) for k, v in np.load(f).items()}

LS = [6, 8, 10, 12, 14]
COL = {L: f'C{i}' for i, L in enumerate(LS)}           # same colours per L as the seed notebook
T_MAX, N_T = 6.0, 601
T = np.linspace(0, T_MAX, N_T)                          # exact grid, dt = 0.01
H0, H1, H1_CTRL = 0.0, 1.25, 0.5
TSTAR = q.tstar(H0, H1, np.arange(3))
print('k* =', np.degrees(q.kstar(H0, H1)).round(3), 'deg;  t*_n =', TSTAR.round(4))
""")

# ---------------------------------------------------------------- 0. evolution checks
md(r"""
## 0. Exact evolution

`quench.evolve` calls `scipy.sparse.linalg.expm_multiply` on the seed's sparse Hamiltonian over a uniform time grid.
Before using it: the norm and $\langle H_1\rangle$ must be conserved, the global flip $P$ must stay a symmetry, and the
result must agree with a dense matrix exponential on a small chain.
""")
code(r"""
L = 8
psi0 = q.cat(L)
Hd = tfim.hamiltonian(L, H1).toarray()
P8 = q.evolve(psi0, L, H1, 2.0, 21)
err_dense = np.abs(P8[-1] - expm(-1j * Hd * 2.0) @ psi0).max()
check('expm_multiply agrees with dense expm at L=8, t=2 (1e-12)', err_dense < 1e-12, f'max |diff| = {err_dense:.1e}')

L = 14
psi0 = q.cat(L)
P14 = q.evolve(psi0, L, H1, T_MAX, N_T)
H14 = tfim.hamiltonian(L, H1)
sub = P14[::20]
norm_err = np.abs(np.linalg.norm(sub, axis=1) - 1).max()
E = np.real(np.einsum('ti,ti->t', sub.conj(), (H14 @ sub.T).T))
par = np.abs(np.einsum('ti,ti->t', sub.conj(), sub[:, ::-1]) - 1).max()
check('L=14: norm conserved over t in [0, 6] (1e-10)', norm_err < 1e-10, f'max |norm - 1| = {norm_err:.1e}')
check('L=14: <H1> conserved (1e-10)', np.abs(E - E[0]).max() < 1e-10,
      f'<H1> = {E[0]:.12f}, max drift {np.abs(E - E[0]).max():.1e}')
check('L=14: <P> = 1 throughout (1e-10)', par < 1e-10, f'max |<P> - 1| = {par:.1e}')
""")

# ---------------------------------------------------------------- A. PCA after a quench
md(r"""
## A. PCA out of equilibrium

**What still holds exactly.** $H_1$ commutes with translations $T$, reflections $R$ and the global flip $P=\prod_iX_i$.
The initial state is invariant under all three, so $\psi(t)$ is too, and $|\psi(t)(s)|^2$ is invariant under cyclic
shifts, reflections and $s\to-s$. Hence, at every $t$:

- $\langle Z_i\rangle=0$ and $Z_i^2=1$, so $\mathrm{Tr}\,C=L$;
- $C_{ij}(t)=G(i-j,t)$ is circulant and symmetric, so PCA's eigenvectors are Fourier modes and its eigenvalues are
  $S(k,t)$, in $\pm k$ pairs;
- $\mathrm{EVR}_1(t)=\max_kS(k,t)/L$, which equals $\langle m^2\rangle(t)$ exactly whenever $k=0$ is the top mode.

**What can change** is which $k$ is on top. Two quenches at $L=12$, $t\in[0,6]$:

- ferromagnet → paramagnet: cat state ($h_0=0$) → $h_1=1.25$, the quench of part B;
- paramagnet → ferromagnet: $h_0=2\to h_1=0.5$, starting from the seed's parity-projected ground state.

Snapshots: $M=5000$ at 31 times ($\Delta t=0.2$). The snapshot estimate of $S(k)$ is the mean per-shot Fourier power
$q_k=\frac1L|\sum_je^{ikj}s_j|^2$, as in the seed, so the error on $\mathrm{EVR}_1$ is $\mathrm{std}(q_{k_1})/(L\sqrt M)$,
with $k_1$ the exact top mode.
""")
code(r"""
L_A, M_A = 12, 5000
QA = {'F->P': (0.0, 1.25), 'P->F': (2.0, 0.5)}
kA = 2 * np.pi * np.arange(L_A) / L_A
COS = np.cos(np.outer(np.arange(L_A), kA))              # S(k) = sum_r cos(kr) G(r)
FOUR = np.exp(1j * np.outer(np.arange(L_A), kA))
iS = np.arange(0, N_T, 20)                              # 31 snapshot times
rng = np.random.default_rng(2026)
A = {}
worst_circ = worst_mean = worst_S = 0
for name, (h0, h1) in QA.items():
    psi0 = q.initial_state(L_A, h0)
    Pt = q.evolve(psi0, L_A, h1, T_MAX, N_T)
    p = np.abs(Pt)**2
    G = q.correlator_t(p)
    S = G @ COS
    m2 = G.mean(1)
    top = np.where(S[:, 0] >= S.max(1) - 1e-12, 0, S.argmax(1))
    evr_sn, err_sn, m2_sn, Ssn, Serr = [], [], [], [], []
    for i in iS:
        Ct = tfim.exact_cov(p[i])
        worst_circ = max(worst_circ, max(abs(Ct[a, b] - G[i, (b - a) % L_A]) for a in range(L_A) for b in range(L_A)))
        worst_mean = max(worst_mean, np.abs(p[i] @ tfim.spins(L_A)).max())
        worst_S = max(worst_S, np.abs(tfim.pca_cov(Ct)[0] - np.sort(S[i])[::-1]).max())
        X = tfim.snapshots(Pt[i], M_A, rng)
        lam = tfim.pca(X)[0]
        qall = np.abs(X @ FOUR)**2 / L_A                     # per-shot Fourier power q_k, (M, L)
        qk = qall[:, top[i]]
        evr_sn.append(lam[0] / lam.sum()); err_sn.append(qk.std() / (L_A * np.sqrt(M_A)))
        m2_sn.append((X.mean(1)**2).mean())
        Ssn.append(qall.mean(0)); Serr.append(qall.std(0) / np.sqrt(M_A))
    A[name] = dict(G=G, S=S, m2=m2, evr=S.max(1) / L_A, top=top, evr_sn=np.array(evr_sn),
                   err_sn=np.array(err_sn), m2_sn=np.array(m2_sn), S_sn=np.array(Ssn), S_err=np.array(Serr))
    print(f'{name}: h0 = {h0}, h1 = {h1}, <m^2>(0) = {m2[0]:.4f}, '
          f'top mode k != 0 at {np.sum(top != 0)} of {N_T} grid times')

check('A1: C(t) circulant at every snapshot time, both quenches (1e-12)', worst_circ < 1e-12, f'max |C_ij - G(i-j)| = {worst_circ:.1e}')
check('A1: <Z_i>(t) = 0 (1e-12)', worst_mean < 1e-12, f'max |<Z_i>| = {worst_mean:.1e}')
check('A1: PCA of the exact C(t) = S(k, t) (1e-12)', worst_S < 1e-12, f'max |diff| = {worst_S:.1e}')
""")

md(r"""
**Short times (prediction A2).** For the cat state, $\langle Z_0Z_r\rangle=1$, $\langle Y_0Y_r\rangle=0$ and
$\langle X_0\rangle=0$, and $\frac{d^2}{dt^2}\langle O\rangle\big|_0=-\langle[H,[H,O]]\rangle$ gives
$G(r,t)=1-4h_1^2t^2+O(t^4)$ for every $r\neq0$: at first the field turns every spin at the same rate, whatever its
neighbours do. So $\langle m^2\rangle=1-4h_1^2(1-1/L)t^2+O(t^4)$.
""")
code(r"""
P_short = q.evolve(q.cat(L_A), L_A, 1.25, 0.004, 5)
G_short = q.correlator_t(np.abs(P_short)**2)
ts = np.linspace(0, 0.004, 5)[1:]
coef = (1 - G_short[1:, 1:]) / ts[:, None]**2             # (t, r != 0)
coef_m2 = (1 - G_short[1:].mean(1)) / ts**2
print('(1 - G(r,t))/t^2 at t = 0.001, r = 1..11:', coef[0].round(5), ' expected 4 h1^2 =', 4 * 1.25**2)
print(f'(1 - <m^2>)/t^2 at t = 0.001: {coef_m2[0]:.5f}, expected 4 h1^2 (1 - 1/L) = {4 * 1.25**2 * (1 - 1 / L_A):.5f}')
check('A2: G(r,t) = 1 - 4 h1^2 t^2 for every r != 0 at t = 1e-3 (relative 1e-3) (prediction)',
      np.abs(coef[0] / (4 * 1.25**2) - 1).max() < 1e-3, f'max rel. dev. {np.abs(coef[0] / (4 * 1.25**2) - 1).max():.1e}')
check('A2: <m^2> = 1 - 4 h1^2 (1 - 1/L) t^2 at t = 1e-3 (relative 1e-3) (prediction)',
      abs(coef_m2[0] / (4 * 1.25**2 * (1 - 1 / L_A)) - 1) < 1e-3)
""")

code(r"""
FP, PF = A['F->P'], A['P->F']
tsn = T[iS]
check('A3: paramagnet -> ferromagnet: k = 0 is the top mode at every snapshot time (prediction)',
      np.all(PF['top'][iS] == 0), f"k != 0 on top at {np.sum(PF['top'][iS] != 0)} of 31 snapshot times, {np.sum(PF['top'] != 0)} of {N_T} grid times")
check('A3: paramagnet -> ferromagnet: <m^2>(t) > <m^2>(0) for all t > 0 (prediction)',
      np.all(PF['m2'][1:] > PF['m2'][0]), f"<m^2>(0) = {PF['m2'][0]:.4f}, min over t > 0: {PF['m2'][1:].min():.4f}, max {PF['m2'].max():.4f}")
off = FP['top'] != 0
check('A4: ferromagnet -> paramagnet: whenever k != 0 is on top, EVR1 < 2/L (prediction)',
      np.all(FP['evr'][off] < 2 / L_A),
      f"k != 0 on top at {off.sum()} grid times; max EVR1 there {FP['evr'][off].max() if off.any() else float('nan'):.4f} (2/L = {2 / L_A:.4f})")
imin = next(i for i in range(1, N_T - 1) if FP['m2'][i] < FP['m2'][i - 1] and FP['m2'][i] <= FP['m2'][i + 1])
check('A5: ferromagnet -> paramagnet: first local minimum of <m^2>(t) within 20% of t*_0 (prediction)',
      abs(T[imin] / TSTAR[0] - 1) < 0.2, f"t_min = {T[imin]:.2f}, <m^2> = {FP['m2'][imin]:.4f}; t*_0 = {TSTAR[0]:.3f}")
for name in QA:
    a = A[name]; ok = a['err_sn'] > 0
    z = (a['evr_sn'][ok] - a['evr'][iS][ok]) / a['err_sn'][ok]
    check(f'A6: {name}: snapshot EVR1 = exact max S(k)/L within shot noise, chi2/dof < 1.5 (prediction)',
          np.mean(z**2) < 1.5, f'chi2/dof = {np.mean(z**2):.2f} over {ok.sum()} times, max |z| = {np.abs(z).max():.2f}')
""")

md(r"""
**What held.** Every exact statement held to $10^{-14}$, and so did the short-time law A2. In the ferromagnet →
paramagnet quench, $k=0$ is on top at 560 of the 601 grid times, and the snapshot $\mathrm{EVR}_1$ follows the exact
value within shot noise ($\chi^2/\text{dof}=1.05$). The 41 exceptions all come where the spectrum is nearly flat
($\mathrm{EVR}_1\le0.143$, against $2/L=0.167$), as A4 said.

**Three predictions failed.**

- **A3: the paramagnet → ferromagnet quench does not keep $k=0$ on top.** $\langle m^2\rangle$ first rises from 0.155 to
  0.265 at $t\approx0.85$, as predicted, but then falls below its initial value (to 0.117). From $t=1.77$ to the end of the
  window the top mode is the $k=\pm2\pi/L$ pair, at 424 of 601 grid times. Each of its two degenerate modes carries up
  to 22% of the variance, about 45% together.
  In real space, $G(r,t)$ turns negative at $r\ge3$ from $t\approx1.6$. My argument was a $t^2$ expansion, valid only
  at early times. Quasiparticle pairs created by the quench separate at up to $2\max_k d\varepsilon_k/dk=4h_1=2$ sites
  per unit time, so the light cone reaches $r=3$ at $t\approx1.5$, about when the lobe appears. Why the lobe is negative
  I have not worked out. On a 12-site ring, positive $G$ at short range and negative $G$ at $r=3$–6 make the longest
  wavelength the largest Fourier component, so PCA's first component becomes $\cos(2\pi j/L)$ and $\sin(2\pi j/L)$: one
  up domain and one down domain.
- **A5: the first minimum of $\langle m^2\rangle$ after the cat quench is at $t=0.83$**, 21% before $t^*_0$, just outside my
  20%. My reason was about the order parameter, i.e. the long-distance correlator. $\langle m^2\rangle=\frac1L\sum_rG(r)$
  also contains the short-distance terms, which do not vanish.
- **A6: in the paramagnet → ferromagnet quench the snapshot $\mathrm{EVR}_1$ sits high** ($\chi^2/\text{dof}=2.86$). When the
  top mode is a $\pm k$ pair, the sample $\lambda_1$ is the larger of two noisy estimates of the same $S(k)$, so it is
  biased up by about one standard error.

The follow-ups below test these explanations. They were written after seeing the failures and one exploratory table at
$L=8$–14 (`Extension_Plan.md`, 00:09). Each reuses the threshold of the prediction it follows up where there is one.
""")

code(r"""
FU = {}
for L in [8, 10, 12, 14]:
    kL = 2 * np.pi * np.arange(L) / L
    G_pf = q.correlator_t(np.abs(q.evolve(q.initial_state(L, 2.0), L, 0.5, T_MAX, N_T))**2)
    S_pf = G_pf @ np.cos(np.outer(np.arange(L), kL))
    top = np.where(S_pf[:, 0] >= S_pf.max(1) - 1e-12, 0, S_pf.argmax(1))
    G_fp = q.correlator_t(np.abs(q.evolve(q.cat(L), L, 1.25, T_MAX, N_T))**2)
    i_g = next(i for i in range(1, N_T - 1) if G_fp[i, L // 2] < G_fp[i - 1, L // 2] and G_fp[i, L // 2] <= G_fp[i + 1, L // 2])
    i_m = next(i for i in range(1, N_T - 1) if G_fp[i].mean() < G_fp[i - 1].mean() and G_fp[i].mean() <= G_fp[i + 1].mean())
    FU[L] = dict(t_neg4=T[np.argmax(G_pf[:, 4] < 0)], t_take=T[np.argmax(top != 0)],
                 modes=sorted(set(np.minimum(top[top != 0], L - top[top != 0]))), t_g=T[i_g], g_min=G_fp[i_g, L // 2],
                 t_m=T[i_m], G_half=G_fp[:, L // 2])
print("            paramagnet -> ferromagnet                      |  cat -> h1 = 1.25")
print(f"{'L':>3} {'G(4,t) < 0 from':>16} {'k != 0 on top from':>19} {'winning n':>10}  | {'1st min <m^2>':>14} {'1st min G(L/2,t)':>17} {'value':>9}")
for L, f in FU.items():
    print(f"{L:>3} {f['t_neg4']:16.2f} {f['t_take']:19.2f} {str(f['modes']):>10}  | {f['t_m']:14.2f} {f['t_g']:17.2f} {f['g_min']:9.1e}")
tn = np.array([FU[L]['t_neg4'] for L in FU])
check('follow-up (A3): G(4,t) first turns negative at the same time at L = 8..14, within 5%',
      (tn.max() - tn.min()) / tn.mean() < 0.05, f'{tn.round(2)}')
check('follow-up (A3): the mode that takes over is the smallest non-zero |k| = 2 pi/L at L = 8, 10, 12',
      all(FU[L]['modes'] == [1] for L in [8, 10, 12]))
check('follow-up (A5): first local minimum of G(L/2, t) within 20% of t*_0 at L = 12 and 14',
      all(abs(FU[L]['t_g'] / TSTAR[0] - 1) < 0.2 for L in [12, 14]), f"t = {FU[12]['t_g']:.2f}, {FU[14]['t_g']:.2f}")
a = A['P->F']; k1 = a['top'][iS]
z_unb = (a['S_sn'][np.arange(len(iS)), k1] / L_A - a['evr'][iS]) / a['err_sn']
z_pca = (a['evr_sn'] - a['evr'][iS]) / a['err_sn']
pair = k1 != 0
print(f'P->F, PCA lambda_1: mean z = {z_pca[~pair].mean():+.2f} when k = 0 is on top, {z_pca[pair].mean():+.2f} when a pair is on top')
check('follow-up (A6): P->F: unbiased <q_k1>/L = exact max S(k)/L, chi2/dof < 1.5', np.mean(z_unb**2) < 1.5,
      f'chi2/dof = {np.mean(z_unb**2):.2f} over {len(z_unb)} times (PCA lambda_1: {np.mean(z_pca**2):.2f})')
""")

md(r"""
The negative lobe appears at the same time at every size, so it is a property of the bulk dynamics, not of the ring.
The ring decides only which $k$ represents it, and at $L\le12$ that is the longest wavelength available. (At $L=14$
the $n=2$ pair sometimes wins too.) The long-distance correlator does what the order-parameter argument said: $G(L/2,t)$
touches zero at $t=1.00$ at $L=12$ and 14, 4.5% before $t^*_0$, while the minimum of $\langle m^2\rangle$ creeps up with
$L$ (0.75, 0.79, 0.83, 0.86). And the PCA bias is the pair effect: the mean $z$ is near zero while $k=0$ is on top and
positive when a pair is.

So out of equilibrium the symmetry statements survive intact, and EVR₁ $=\langle m^2\rangle$ survives as long as $k=0$
stays on top. What breaks is the assumption that it does. After a quench into the ferromagnet, PCA's first component is a
long-wavelength domain pattern, not the magnetization.
""")

code(r"""
# FIG: ising_ext_pca
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for j, (name, title) in enumerate([('F->P', r'cat ($h_0=0$) $\to h_1=1.25$'), ('P->F', r'$h_0=2\to h_1=0.5$')]):
    a = A[name]
    ax[j].plot(T, a['m2'], '-', color='C3', lw=1.2, label=r'exact $\langle m^2\rangle=S(0)/L$')
    ax[j].plot(T, a['evr'], '--', color='k', lw=0.8, label=r'exact $\max_k S(k)/L$')
    ax[j].errorbar(tsn, a['evr_sn'], a['err_sn'], fmt='o', color='C3', ms=3.5, label=f'snapshot EVR$_1$, $M={M_A}$')
    ax[j].axhline(1 / L_A, color='gray', lw=0.6, ls=':')
    ax[j].set_xlabel('$t$'); ax[j].set_title(f'$L={L_A}$: {title}', fontsize=10)
ax[0].plot(T, FU[12]['G_half'], '-', color='C0', lw=0.9, label=r'exact $G(L/2,t)$')
for t_ in TSTAR[:2]:
    ax[0].axvline(t_, color='gray', lw=0.6, ls='--')
ax[0].set_ylabel(r'EVR$_1$, $\langle m^2\rangle$, $G(L/2,t)$'); ax[1].set_ylabel(r'EVR$_1$, $\langle m^2\rangle$'); ax[0].legend(fontsize=8)
a = A['P->F']
for n, c in [(0, 'C3'), (1, 'k'), (2, 'C1'), (3, 'C2')]:
    ax[2].plot(T, a['S'][:, n], '-', color=c, lw=1.1, label=f'$k=2\\pi\\cdot{n}/L$' if n else '$k=0$')
for n, c in [(0, 'C3'), (1, 'k')]:
    ax[2].errorbar(tsn, a['S_sn'][:, n], a['S_err'][:, n], fmt='o', color=c, ms=3)
ax[2].set_xlabel('$t$'); ax[2].set_ylabel('$S(k,t)$ = eigenvalues of $C$')
ax[2].set_title(r'$h_0=2\to h_1=0.5$: exact $S(k,t)$, points from shots', fontsize=10); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------- B. echo
md(r"""
## B. A dynamical quantum phase transition in the snapshots

### Fully polarized snapshots are the Loschmidt echo

Start from the cat state $\psi_0=(|{\Uparrow}\rangle+|{\Downarrow}\rangle)/\sqrt2$, the exact $h_0=0$ ground state of the
finite chain in the even sector. It is built directly, not from the solver. $H_1$ commutes with $P$ and $P\psi_0=\psi_0$,
so $P\psi(t)=\psi(t)$. Since $P|{\Uparrow}\rangle=|{\Downarrow}\rangle$,
$$a(t)\equiv\langle{\Uparrow}|\psi(t)\rangle=\langle{\Uparrow}|P\psi(t)\rangle=\langle{\Downarrow}|\psi(t)\rangle .$$
Then $\langle\psi_0|\psi(t)\rangle=\tfrac1{\sqrt2}(a+a)=\sqrt2\,a$, and
$$\mathcal L(t)\equiv|\langle\psi_0|\psi(t)\rangle|^2=2|a|^2=P_{\Uparrow}(t)+P_{\Downarrow}(t).$$
The Loschmidt echo is the probability that a snapshot is fully polarized, either way. An experiment can count it. This
is how the DQPT was first observed with trapped ions (Jurcevic *et al.*, PRL 119, 080501 (2017)), there from a
polarized initial state.

### Closed form

Jordan–Wigner maps the even sector to free fermions with antiperiodic momenta $k=(2n+1)\pi/L$. With Bogoliubov angles
$\tan2\theta_k(h)=\sin k/(h-\cos k)$ and $\Delta\theta_k=\theta_k(h_1)-\theta_k(h_0)$, the initial state is a product of
BCS pairs of $H_1$'s quasiparticles, $\cos\Delta\theta_k|0\rangle+i\sin\Delta\theta_k|k,-k\rangle$, and the pair costs
$2\varepsilon_k$ with $\varepsilon_k=2\sqrt{1+h_1^2-2h_1\cos k}$ (so that $E_0=-\frac12\sum_k\varepsilon_k$, as in the
seed). So
$$\mathcal L(t)=\prod_{k>0}\big|\cos^2\Delta\theta_k+\sin^2\Delta\theta_k\,e^{-2i\varepsilon_kt}\big|^2=\prod_{k>0}\big[1-\sin^22\Delta\theta_k\,\sin^2\varepsilon_kt\big],$$
$$\sin2\Delta\theta_k=\frac{(h_1-h_0)\sin k}{\sqrt{1+h_0^2-2h_0\cos k}\,\sqrt{1+h_1^2-2h_1\cos k}}\ \xrightarrow{h_0=0}\ \frac{h_1\sin k}{\sqrt{1+h_1^2-2h_1\cos k}} .$$
The rate function is $\lambda_L(t)=-\frac1L\ln\mathcal L(t)$, and
$\lambda_\infty(t)=-\frac1{2\pi}\int_0^\pi\ln[1-\sin^22\Delta\theta_k\sin^2\varepsilon_kt]\,dk$.

A factor vanishes only if $\sin^22\Delta\theta_{k^*}=1$, i.e. $\Delta\theta_{k^*}=\pi/4$, which needs
$\cos k^*=(1+h_0h_1)/(h_0+h_1)\in[-1,1]$: a quench across $h_c$. Then $\lambda_\infty$ has cusps at
$t^*_n=(2n+1)\pi/2\varepsilon_{k^*}$. For $h_0=0$, $\cos k^*=1/h_1$ and $\varepsilon_{k^*}=2\sqrt{h_1^2-1}$.

**Choice of quench (from the plan).** With $10^4$ shots at $L=14$ the echo must stay above about $10^{-3}$, so
$\lambda\lesssim0.49$. Hand quadrature gave $\lambda_\infty(t^*_0)\approx0.55$ for $h_1=2$, 0.43 for 1.5 and 0.335 for
1.25. I took $h_1=1.25$: $k^*=36.87^\circ$, $\varepsilon_{k^*}=3/2$, $t^*_n=(2n+1)\pi/3$. The control is $h_1=0.5$,
inside the ferromagnet, where $\sin^22\Delta\theta_k\le h_1^2=0.25$ and nothing can vanish.
""")

code(r"""
M_B = 10_000
iB = np.arange(0, N_T, 10)                               # 61 snapshot times, dt = 0.1
rng = np.random.default_rng(18)
t0 = time.time()
B = {}
for h1 in [H1, H1_CTRL]:
    for L in LS:
        psi0 = q.cat(L)
        Pt = P14 if (L == 14 and h1 == H1) else q.evolve(psi0, L, h1, T_MAX, N_T)
        counts = np.array([q.polarized_count(tfim.snapshots(Pt[i], M_B, rng)) for i in iB])
        B[h1, L] = dict(echo=q.echo(psi0, Pt), pol=q.polarized(Pt), n=counts,
                        ff=q.echo_L(L, T, H0, h1), ff_R=q.echo_L(L, T, H0, h1, bc='R'))
print(f'exact evolution and {len(iB)} x {M_B} snapshots for 2 quenches x {len(LS)} sizes in {time.time() - t0:.1f} s')

print(f"\n{'h1':>5} {'L':>3} {'max|P_pol - echo|':>18} {'max|FF(NS) - ED|':>17} {'max|FF(periodic) - ED|':>23}")
w_pol = w_ns = 0; w_r = np.inf
for (h1, L), b in B.items():
    d_pol, d_ns, d_r = np.abs(b['pol'] - b['echo']).max(), np.abs(b['ff'] - b['echo']).max(), np.abs(b['ff_R'] - b['echo']).max()
    w_pol, w_ns, w_r = max(w_pol, d_pol), max(w_ns, d_ns), min(w_r, d_r)
    print(f'{h1:>5} {L:>3} {d_pol:18.1e} {d_ns:17.1e} {d_r:23.3f}')
check('B1: P(all up) + P(all down) = ED echo, every t and L (1e-12)', w_pol < 1e-12, f'max |diff| = {w_pol:.1e}')
check('B2: closed form with antiperiodic k = ED echo, L = 6..14, h1 = 1.25 and 0.5 (1e-10) (prediction)', w_ns < 1e-10,
      f'max |diff| = {w_ns:.1e}')
check('B2: closed form with periodic k misses the ED echo by > 1e-3 at every L (prediction)', w_r > 1e-3,
      f'smallest max |diff| = {w_r:.3f}')
""")

md(r"""
The identity holds to rounding, and the closed form with antiperiodic momenta reproduces exact diagonalization to
$8\times10^{-13}$ at every size, for both quenches, over 601 times. With periodic momenta it is off by 0.2 to 0.8, so
the momentum set is not a detail. The cat state lives in the even sector, and the even sector is antiperiodic.
""")

md(r"""
### The snapshot estimate

Each of the 61 times gets $M=10^4$ fresh snapshots. The count $n$ of fully polarized shots is binomial with the exact
$\mathcal L(t)$, so $z=(n/M-\mathcal L)/\sqrt{\mathcal L(1-\mathcal L)/M}$ should have unit variance. $t=0$ is excluded,
where $\mathcal L=1$ and every shot is polarized.
""")
code(r"""
def zscores(h1):
    z = []
    for L in LS:
        b = B[h1, L]; p = b['echo'][iB][1:]; n = b['n'][1:]
        z.append((n / M_B - p) / np.sqrt(p * (1 - p) / M_B))
    return np.concatenate(z)
zB = zscores(H1); zC = zscores(H1_CTRL)
check('B3: snapshot echo agrees with exact within binomial errors, h1 = 1.25: chi2/dof in [0.75, 1.25] (prediction)',
      0.75 <= np.mean(zB**2) <= 1.25, f'chi2/dof = {np.mean(zB**2):.3f} over {len(zB)} (L, t) points, max |z| = {np.abs(zB).max():.2f}')
check('control h1 = 0.5: snapshot echo within binomial errors (chi2/dof within 3 sigma of 1)',
      abs(np.mean(zC**2) - 1) < 3 * np.sqrt(2 / len(zC)), f'chi2/dof = {np.mean(zC**2):.3f} over {len(zC)} points')
p14 = B[H1, 14]['echo'][iB]
print(f"L=14, h1=1.25: fewest polarized shots at one time: {B[H1, 14]['n'].min()} of {M_B} "
      f"(exact echo {p14[np.argmin(B[H1, 14]['n'])]:.2e}); times with zero counts: {np.sum(B[H1, 14]['n'] == 0)}")
""")

md(r"""
Counting fully polarized shots measures the echo as well as binomial statistics allow: $\chi^2/\text{dof}=0.97$ over
300 points, with no point beyond $3\sigma$. The weak spot is the deepest dip at $L=14$, where the exact echo is
$3\times10^{-4}$, i.e. three expected shots in $10^4$. One of the 61 times there had no polarized shot at all.
""")

md(r"""
### The thermodynamic limit, and how close $L\le14$ gets

$\lambda_\infty(t)$ comes from adaptive quadrature, split at $k^*$ where the integrand has a logarithmic singularity
at $t^*_n$. First a check of the quadrature against the closed form at $L=10^6$.

**Kink size (prediction B5).** Near $k^*$ and $t^*_n$, write $\delta k=k-k^*$, $\tau=t-t^*_n$. Then
$1-\sin^22\Delta\theta_k\sin^2\varepsilon_kt\approx A\,\delta k^2+(B\,\delta k+C\tau)^2$ with
$A=4h_1^2\sin^2k^*/\varepsilon_{k^*}^2$, $B=\varepsilon'_{k^*}t^*_n$, $C=\varepsilon_{k^*}$. Completing the square and
using $\int\ln(x^2+\beta^2)\,dx=\text{analytic}+2\pi|\beta|$, the non-analytic part of $\lambda_\infty$ is
$-C\sqrt A\,|\tau|/(A+B^2)$: a cusp pointing up, with slope jump $-2C\sqrt A/(A+B^2)$. For $h_1=1.25$: $A=1$, $B=2t^*_n$,
$C=3/2$, so the jumps are $-0.557$, $-0.074$, $-0.027$. The cusps weaken fast because $B$ grows with $t^*_n$.
""")
code(r"""
lam_inf = cached('lam_inf_h1.25', lambda: dict(lam=q.rate_inf(T, H0, H1)))['lam']
lam_ctrl = cached('lam_inf_h0.5', lambda: dict(lam=q.rate_inf(T, H0, H1_CTRL)))['lam']
def big_L():
    Lb = 10**6; kb = q.momenta(Lb)
    return dict(lam=np.array([q.log_factor(kb, t, H0, H1).sum() / Lb for t in T[iB]]))
lam_big = cached('lam_L1e6_h1.25', big_L)['lam']
d_big = np.abs(lam_big - lam_inf[iB]).max()
check('quadrature lambda_inf agrees with the closed form at L = 10^6 (1e-4)', d_big < 1e-4, f'max |diff| = {d_big:.1e}')

lam_t0 = q.rate_inf(TSTAR[0], H0, H1)
check('B4: lambda_inf(t*_0) in [0.28, 0.39] (hand quadrature 0.335) (prediction)', 0.28 <= lam_t0 <= 0.39, f'{lam_t0:.4f}')
for n, pred in [(0, -0.557), (1, -0.074)]:
    left, right = q.one_sided_slopes(TSTAR[n], H0, H1)
    check(f'B5: slope jump of lambda_inf at t*_{n} = {pred} within 10% (prediction)', abs((right - left) / pred - 1) < 0.1,
          f'left {left:+.4f}, right {right:+.4f}, jump {right - left:+.4f}; local formula {q.kink_jump(H0, H1, n):+.4f}')
left, right = q.one_sided_slopes(TSTAR[2], H0, H1)
print(f't*_2: jump {right - left:+.4f}, local formula {q.kink_jump(H0, H1, 2):+.4f}')

fine = cached('lam_inf_fine_h1.25', lambda: dict(t=np.linspace(0.5, 1.5, 1001), lam=q.rate_inf(np.linspace(0.5, 1.5, 1001), H0, H1)))
t_peak = fine['t'][np.argmax(fine['lam'])]
check('B6: the maximum of lambda_inf on [0.5, 1.5] is at t*_0 within 0.001 (prediction)', abs(t_peak - TSTAR[0]) <= 0.001 + 1e-12,
      f'argmax at t = {t_peak:.3f}, t*_0 = {TSTAR[0]:.4f}')
""")

md(r"""
The cusp is where the formula puts it, with the slope jump the local expansion gives: $-0.557$ at $t^*_0$, $-0.074$ at
$t^*_1$, $-0.027$ at $t^*_2$. (In the first build the $t^*_1$ value came back NaN, because rounding pushed
$1-\sin^22\Delta\theta\sin^2\varepsilon t$ below zero next to $k^*$. The factor is now evaluated as
$\cos^22\Delta\theta+\sin^22\Delta\theta\cos^2\varepsilon t$.) Only the first cusp is strong. The later ones are
seven and twenty times weaker.
""")

code(r"""
e14 = B[H1, 14]['echo']; w = T <= 1.5
check('B7: L=14 exact echo >= 1e-3 on t in [0, 1.5] (prediction)', e14[w].min() >= 1e-3,
      f'min echo = {e14[w].min():.2e} at t = {T[w][np.argmin(e14[w])]:.2f}')
lamL = {L: -np.log(B[H1, L]['echo']) / L for L in LS}
win = (T >= 0.8) & (T <= 1.3)
print(f"{'L':>3} {'nearest k_n to k* (deg)':>24} {'max lambda_L on [0.8,1.3]':>26} {'at t':>6}   lambda_inf(t*_0) = {lam_t0:.4f}")
for L in LS:
    kn = np.degrees(q.momenta(L)); kn_near = kn[np.argmin(np.abs(kn - np.degrees(q.kstar(H0, H1))))]
    print(f'{L:>3} {kn_near:24.2f} {lamL[L][win].max():26.4f} {T[win][np.argmax(lamL[L][win])]:6.2f}')
check('B8: L=14 overshoots near t*_0: max lambda_14 on [0.8, 1.3] > lambda_inf(t*_0) + 0.05 (prediction)',
      lamL[14][win].max() > lam_t0 + 0.05, f'{lamL[14][win].max():.4f} vs {lam_t0 + 0.05:.4f}')
check('B8: L=10 undershoots near t*_0: max lambda_10 on [0.8, 1.3] < lambda_inf(t*_0) (prediction)',
      lamL[10][win].max() < lam_t0, f'{lamL[10][win].max():.4f} vs {lam_t0:.4f}')
early = T <= TSTAR[0] / 2
d14 = np.abs(lamL[14][early] - lam_inf[early]).max()
check('B9: |lambda_14 - lambda_inf| < 1e-3 for t <= t*_0/2 (prediction)', d14 < 1e-3, f'max |diff| = {d14:.1e}')
lam1000 = q.rate_L(1000, T, H0, H1)
d1000 = np.abs(lam1000 - lam_inf).max()
check('B10: closed form at L = 1000 within 0.02 of lambda_inf on [0, 6] (prediction)', d1000 < 0.02,
      f'max |diff| = {d1000:.4f} at t = {T[np.argmax(np.abs(lam1000 - lam_inf))]:.2f}')
""")

md(r"""
**B7 failed.** I required the $L=14$ echo to stay above $10^{-3}$ up to $t=1.5$. Its minimum is $3.1\times10^{-4}$, at
$t=1.01$. My hand estimate, 0.0018, was taken at $t^*_0$ itself, where the exact echo is 0.0017. I missed that
the dip is not at $t^*_0$. At finite $L$ the echo is a product of $L/2$ factors, and none of them vanishes unless an
allowed momentum hits $k^*$ exactly. At $L=14$, $k=3\pi/14=38.57^\circ$ is $1.7^\circ$ from $k^*$. Its factor bottoms out
at $\cos^22\Delta\theta_k$ when $\varepsilon_kt=\pi/2$, which is earlier than $t^*_0$ because $\varepsilon_k>\varepsilon_{k^*}$.
The follow-up tests that this one factor sets the dip (written after the failure).
""")
code(r"""
k1 = 3 * np.pi / 14
t_dip, floor = np.pi / (2 * q.eps(k1, H1)), q.cos2dtheta(k1, H0, H1)**2
t_min14 = T[w][np.argmin(e14[w])]
rest = np.exp(-(q.log_factor(q.momenta(14), t_dip, H0, H1).sum() - q.log_factor(k1, t_dip, H0, H1)))
print(f'k = 3 pi/14: floor cos^2(2 dtheta) = {floor:.2e} at t = pi/(2 eps_k) = {t_dip:.4f}; other six factors there: {rest:.3f}')
print(f'L=14 echo exactly at t*_0 (closed form): {q.echo_L(14, TSTAR[0], H0, H1):.2e}, lambda_14 = {q.rate_L(14, TSTAR[0], H0, H1):.3f}'
      '  (hand estimates in the plan: 0.0018, 0.45)')
check('follow-up (B7): the L=14 minimum sits at pi/(2 eps_k) for k = 3 pi/14 within one grid step (0.01)',
      abs(t_min14 - t_dip) <= 0.01, f'minimum at t = {t_min14:.2f}, pi/(2 eps_k) = {t_dip:.4f}')
""")

md(r"""
**What finite $L$ can and cannot show.** Before the first cusp the finite chains agree with $\lambda_\infty$: at
$L=14$ to $5\times10^{-4}$ up to $t^*_0/2$. Near $t^*_0$ each size is dominated by its momentum closest to $k^*$. $L=14$,
with a momentum $1.7^\circ$ away, overshoots to 0.577; $L=8$ and 10, with nothing closer than $14^\circ$, stay below
$\lambda_\infty(t^*_0)=0.331$. So the approach to the cusp is not monotonic in $L$, and no size up to 14 shows a kink:
every finite-$L$ curve is smooth. After $t\approx1.5$ the curves oscillate wildly around $\lambda_\infty$. Quasiparticles
move at up to $v=2$, so a ring of $L$ sites sees its own revivals after about $L/2v$, which is 3.5 at $L=14$. The second
and third cusps, at 3.14 and 5.24, are out of reach and seven to twenty times weaker in any case.

The closed form, verified against ED at every $L\le14$, has no such limit. At $L=1000$ it is within 0.004 of
$\lambda_\infty$ on the whole window, the worst point being the second cusp. The right panel of the figure below shows the
first cusp emerging between $L=50$ and 1000.

**Control.** For $h_1=0.5$, inside the ferromagnet, $\lambda_\infty$ peaks at 0.059 and is smooth everywhere: the
largest one-sided slope difference on the grid is $6\times10^{-12}$, against 0.557 at the cusp of the main quench. The
echo stays above 0.4 at $L=14$, and the snapshot estimate agrees with it ($\chi^2/\text{dof}=0.98$).
""")

code(r"""
def ctrl_slopes():
    d = np.array([np.subtract(*q.one_sided_slopes(t, H0, H1_CTRL)[::-1]) for t in T[1:-1]])
    return dict(jump=d)
jump_ctrl = cached('slopes_h0.5', ctrl_slopes)['jump']
check('B11: control h1 = 0.5: max lambda_inf < 0.069 (prediction)', lam_ctrl.max() < 0.069, f'max = {lam_ctrl.max():.4f}')
check('B11: control h1 = 0.5: no kink, one-sided slope difference < 1e-3 at every grid time (prediction)',
      np.abs(jump_ctrl).max() < 1e-3, f'max |jump| = {np.abs(jump_ctrl).max():.1e}')
d_ctrl14 = np.abs(-np.log(B[H1_CTRL, 14]['echo']) / 14 - lam_ctrl).max()
print(f"control: max |lambda_14 - lambda_inf| on [0, 6] = {d_ctrl14:.1e}; min echo at L=14: {B[H1_CTRL, 14]['echo'].min():.3f}")
deph = q.rate_dephased(H0, H1)
check('B12: dephased limit lambda_inf(t -> inf) = 0.22 within 10% (prediction)', abs(deph / 0.22 - 1) < 0.1, f'{deph:.4f}')
print(f'mean of lambda_inf over t in [4, 6]: {lam_inf[T >= 4].mean():.4f}')
""")

code(r"""
# FIG: ising_ext_echo
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
a = ax[0]
for L in [8, 10, 12, 14]:
    b = B[H1, L]; n = b['n'].astype(float); ok = n > 0
    ph = n[ok] / M_B; lam_sn = -np.log(ph) / L; err = np.sqrt(ph * (1 - ph) / M_B) / (ph * L)
    a.plot(T, lamL[L], '-', color=COL[L], lw=0.9)
    a.errorbar(T[iB][ok], lam_sn, err, fmt='o', color=COL[L], ms=2.8, elinewidth=0.8, label=f'$L={L}$')
a.plot(T, lam_inf, '-', color='k', lw=1.6, label=r'$L\to\infty$')
b = B[H1_CTRL, 14]; ph = b['n'] / M_B
a.plot(T, lam_ctrl, '-', color='gray', lw=1.2)
a.errorbar(T[iB], -np.log(ph) / 14, np.sqrt(ph * (1 - ph) / M_B) / (ph * 14), fmt='s', color='gray', ms=2.5,
           elinewidth=0.8, label=r'control $h_1=0.5$, $L=14$')
for t_ in TSTAR:
    a.axvline(t_, color='gray', lw=0.6, ls=':')
a.set_xlabel('$t$'); a.set_ylabel(r'$\lambda(t)=-\ln(\mathrm{polarized\ fraction})/L$')
a.set_title(r'cat $\to h_1=1.25$: points from $10^4$ snapshots, lines exact', fontsize=10)
a.legend(fontsize=8, ncol=3, loc='upper right'); a.set_ylim(0, 0.8)
a = ax[1]
sizes = {14: COL[14], 50: '#9ecae1', 200: '#4292c6', 1000: '#08519c'}
for L, c in sizes.items():
    a.plot(fine['t'], q.rate_L(L, fine['t'], H0, H1), '-', color=c, lw=1.6 if L == 1000 else 1.2, label=f'closed form, $L={L}$')
a.plot(fine['t'], fine['lam'], '--', color='k', lw=1.0, label=r'$L\to\infty$')
a.axvline(TSTAR[0], color='gray', lw=0.6, ls=':')
a.set_xlim(0.5, 1.5); a.set_xlabel('$t$'); a.set_ylabel(r'$\lambda(t)$')
a.set_title(r'the first cusp, $t^*_0=\pi/3$', fontsize=10); a.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------- C. measurement cost (follow-up)
md(r"""
## C. What would a sharper cusp cost? (follow-up, added 2026-12-18, 06:50)

*Added after the extension was finished, while the portfolio page was being reorganized. This is a computation from
the closed form, not a test of a prediction. Another assistant first computed the table below from `quench.echo_L`
during a review of the page; this section reproduces it, and its two checks were written after the numbers had been
seen.*

Section B leaves a tension. The cusp in $\lambda(t)$ sharpens only as $L$ grows, which is the seed's lesson for the
Binder crossing too: the bottleneck is system size. But the quantity that shows the cusp is a probability that falls
exponentially with $L$,
$$\mathcal L_L(t)=e^{-L\lambda_L(t)},$$
so the number of snapshots needed to catch even a few fully polarized ones grows as $e^{L\lambda}$. At $t^*_0$, where
$\lambda_\infty(t^*_0)=0.331$, that is a factor of 10 every 7 sites.

Below: the closed-form echo at $t^*_0$ (antiperiodic momenta, checked against ED for $L\le14$ in B2), and the mean
number of shots that gives 10 fully polarized ones, $10/\mathcal L_L(t^*_0)$. Ten such shots measure the echo to about
30%. Resolving a kink in $\lambda$ takes far more, at many times, so these numbers are a lower bound on the cost of
seeing the cusp.
""")

code(r"""
LC = np.arange(6, 101, 2)
EC = np.array([q.echo_L(L, TSTAR[0], H0, H1) for L in LC])
t_win = np.linspace(0.5, 1.5, 1001)
EMIN = np.array([q.echo_L(L, t_win, H0, H1).min() for L in LC])
lam_c = q.rate_inf(TSTAR[0], H0, H1)
dk = np.array([np.degrees(np.abs(q.momenta(L) - q.kstar(H0, H1)).min()) for L in LC])
print(f"lambda_inf(t*_0) = {lam_c:.4f}: a factor of 10 every {np.log(10) / lam_c:.2f} sites")
print(f"{'L':>4} {'nearest k_n to k* (deg)':>24} {'echo at t*_0':>13} {'10/echo':>10} {'min echo on [0.5,1.5]':>22} {'exp(-L lam_inf)':>16}")
for L in [8, 10, 12, 14, 16, 20, 24, 32, 50, 64, 100]:
    i = np.flatnonzero(LC == L)[0]
    print(f'{L:>4} {dk[i]:24.2f} {EC[i]:13.3e} {10 / EC[i]:10.3e} {EMIN[i]:22.3e} {np.exp(-L * lam_c):16.3e}')
quoted = {14: 1.66e-3, 20: 5.22e-3, 32: 4.17e-5, 50: 2.25e-7, 100: 8.92e-15}
rel = max(abs(EC[LC == L][0] / v - 1) for L, v in quoted.items())
check('follow-up (C): the review\'s echo at t*_0 for L = 14, 20, 32, 50, 100, reproduced to its printed digits',
      rel < 5e-3, f'max relative difference {rel:.1e}')
fit = LC >= 16
slope = -np.polyfit(LC[fit], np.log(EC[fit]), 1)[0]
check('follow-up (C): ln echo(t*_0) falls with L at lambda_inf(t*_0) within 5% (fit over L = 16-100)',
      abs(slope / lam_c - 1) < 0.05, f'slope {slope:.4f} per site against {lam_c:.4f}')
r = EC / np.exp(-LC * lam_c)
print(f'echo / exp(-L lam_inf) at t*_0 over L = 6-100: from {r.min():.1e} (L = {LC[r.argmin()]}) to {r.max():.1f} (L = {LC[r.argmax()]})')
print(f'largest L with 10/echo(t*_0) <= 1e4 shots: {LC[10 / EC <= 1e4].max()}')
""")

code(r"""
# FIG: ising_ext_cost
fig, a = plt.subplots(figsize=(7.4, 3.9))
a.axvspan(5, 15, color='C0', alpha=0.08, lw=0)
a.text(10, 2e15, 'ED\n$L\\leq14$', ha='center', fontsize=8, color='C0')
LL = np.linspace(6, 100, 200)
a.semilogy(LL, 10 * np.exp(LL * lam_c), '-', color='k', lw=1.1, label=r'$10\,e^{L\lambda_\infty(t^*_0)}$')
a.semilogy(LC, 10 / EC, 'o', color='C3', ms=3.8, label=r'closed form, $10/\mathcal{L}_L(t^*_0)$')
a.axhline(1e4, color='gray', ls='--', lw=0.8)
a.text(99, 2e4, r'$10^4$ shots per time point in this project', ha='right', fontsize=8, color='gray')
a.set_xlim(5, 101); a.set_ylim(10, 1e17)
a.set_xlabel('chain length $L$'); a.set_ylabel('shots for 10 fully polarized ones')
a.set_title(r'cat $\to h_1=1.25$, at the first cusp $t^*_0=\pi/3$', fontsize=10)
a.legend(fontsize=8, loc='upper left', bbox_to_anchor=(0.12, 1))
plt.tight_layout(); plt.show()
""")

md(r"""
The cost follows $e^{L\lambda_\infty}$ on average, and the fit over $L=16$–100 gives a growth rate within 3% of
$\lambda_\infty(t^*_0)$. Around that trend each size scatters, for the reason found in B7 and B8: the echo at $t^*_0$
depends on how close the nearest allowed momentum lies to $k^*$. $L=14$, with a momentum $1.7^\circ$ away, needs about
6000 shots; $L=20$, whose nearest momentum is $8^\circ$ away, needs about 1900. Sizes with a momentum almost on $k^*$
are harder than the trend: $L=24$ ($0.6^\circ$ away) by a factor of 14, and $L=44$ ($0.05^\circ$) by about 600. Before
$t^*_0$ the echo dips lower still, as B7 found at $L=14$: its minimum on $[0.5,1.5]$ is 2.5 to 7 times below its value
at $t^*_0$, at every size up to 100.

With $10^4$ shots per time point, as in this project, ten polarized shots at $t^*_0$ are within reach up to $L=22$ and
not beyond. The right panel of the echo figure shows the kink emerging only between $L=50$ and 1000, and already at
$L=50$ the lower bound is about $4\times10^7$ shots per time point; at $L=100$ it is $10^{15}$. Larger systems make the
transition sharper and the snapshots that show it exponentially rarer.
""")

# ---------------------------------------------------------------- verdict
md(r"""
## Verdict on the predictions

Part A, PCA after a quench:

1. **Symmetry survives (A1, A2): held exactly.** Circulant covariance, Fourier eigenvectors, eigenvalues $S(k,t)$, and the
   short-time law $G(r,t)=1-4h_1^2t^2$, all to the precision checked.
2. **$k=0$ stays on top after a quench into the ferromagnet (A3): failed.** From $t\approx1.8$ the longest-wavelength
   pair wins, because $G(r,t)$ turns negative at $r\ge3$, at the same time for every $L$ from 8 to 14.
3. **A non-zero $k$ only wins when nothing dominates (A4): held** for the quench into the paramagnet.
4. **$\langle m^2\rangle$ dips at $t^*_0$ (A5): failed by a hair** (21% early, 20% allowed). The long-distance correlator
   $G(L/2,t)$, which is what my argument was about, touches zero at $t=1.00$.
5. **Snapshot EVR₁ within shot noise (A6): held into the paramagnet, failed into the ferromagnet**, where the top mode is
   a degenerate pair and the sample $\lambda_1$ is biased up. The unbiased Fourier power passes.

Part B, the echo:

6. **Polarized fraction = echo (B1), closed form = ED with antiperiodic momenta (B2), snapshots within binomial errors
   (B3): held.**
7. **The cusp (B4–B6): held.** $\lambda_\infty(t^*_0)=0.331$ against my hand value of 0.335. The slope jumps match the
   local expansion at $t^*_0$, $t^*_1$ and $t^*_2$, and the maximum sits at $t^*_0$.
8. **The echo stays above $10^{-3}$ at $L=14$ (B7): failed.** The dip is $3.1\times10^{-4}$, set by the one momentum
   $1.7^\circ$ from $k^*$, and it comes earlier than $t^*_0$.
9. **Finite size (B8–B10): held.** $L=14$ overshoots, $L=10$ undershoots, early times agree, $L=1000$ is within 0.004.
10. **Control and long-time limit (B11, B12): held.** No cusp inside the ferromagnet; $\lambda_\infty\to0.220$.

Section C is a follow-up computation, not a prediction. Its two checks pass: the review's table is reproduced, and the
cost of catching polarized shots at $t^*_0$ grows as $e^{L\lambda_\infty(t^*_0)}$, a factor of 10 every 7 sites.

The fully polarized fraction is an $L$-point quantity: it is the probability that all $L$ spins agree. PCA, which sees only
$\langle Z_iZ_j\rangle$, cannot extract it. The mean squared magnetization $\langle m^2\rangle$, which is $\mathrm{EVR}_1$ while $k=0$ is on top,
has no sharp feature at $t^*_0$. Reading the DQPT off snapshots requires counting a specific bit string, which is what the ion-trap experiment did.

**Not done here:** larger chains, where $t^*_1$ would be visible before revivals (the closed form says how large); the
general $h_0\neq0$ quench, where the polarized fraction is no longer the echo; and readout error, which hits an
$L$-point quantity hard, since every one of the $L$ bits must be read correctly.
""")

# ---------------------------------------------------------------- summary
md("## Summary of checks")
code(r"""
for name, ok in CHECKS: print(f"{'PASS' if ok else 'FAIL'}  {name}")
print(f"\n{sum(ok for _, ok in CHECKS)}/{len(CHECKS)} passed")
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
ExecutePreprocessor(timeout=3600, kernel_name='python3').preprocess(nb, {'metadata': {'path': str(HERE)}})
nbf.write(nb, HERE / 'Quench_Snapshots.ipynb')
print('wrote Quench_Snapshots.ipynb')
