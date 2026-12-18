"""Summary tables and checks for run_more.py (Extension_Plan.md, second follow-up)."""
import numpy as np

import bg
from bg_ext import CACHE

CRIT_T = 44   # of 50 within +-2 sigma
CRIT_C = 90   # of 100
BAND50 = 3 / np.sqrt(50)


def verdict(ok):
    return 'PASS' if ok else 'FAIL'


z = np.load(CACHE / 'tsweep.npz')
T = z['T']
mix, pure = z['fixed Gaussian'], z['pure flow']   # (seed, T, [dF, dF_err, z_dF, ess, z_lnZ])
ex = np.array([bg.exact(beta=1 / t)['dF'] for t in T])

print('A. Temperature transfer, 50 seeds x 2e5 samples, flow trained at T = 1 only')
print(f"{'T':>4} {'exact dF':>9} | {'mixture mean +- sem':>20} {'<z>':>6} {'cov/50':>6} {'ESS':>6} | "
      f"{'pure mean +- sem':>20} {'<z>':>6} {'cov/50':>6} {'ESS':>6}")
for i, t in enumerate(T):
    row = f'{t:4.1f} {ex[i]:+9.4f} |'
    for a in (mix, pure):
        m, s = a[:, i, 0].mean(), a[:, i, 0].std(ddof=1) / np.sqrt(len(a))
        row += (f' {m:+10.4f} +- {s:.4f} {a[:, i, 2].mean():+6.2f} {int((abs(a[:, i, 2]) < 2).sum()):6d}'
                f' {a[:, i, 3].mean():6.3f} |')
    print(row)


def crossing(curve):
    j = np.where(np.diff(np.sign(curve)) != 0)[0][0]
    return T[j] + (T[j + 1] - T[j]) * curve[j] / (curve[j] - curve[j + 1])


rng = np.random.default_rng(0)
Tstar = crossing(mix[:, :, 0].mean(0))
boot = [crossing(mix[rng.integers(0, len(mix), len(mix)), :, 0].mean(0)) for _ in range(2000)]
Tstar_err = np.std(boot, ddof=1)
print(f'\nzero crossing of the mixture curve: T* = {Tstar:.4f} +- {Tstar_err:.4f} (bootstrap over seeds); exact 2')

i1 = list(T).index(1.0)
lo = T <= 1.4 + 1e-9
cov_mix = (abs(mix[:, :, 2]) < 2).sum(0)
cov_pure = (abs(pure[:, :, 2]) < 2).sum(0)
print('\nchecks')
print(f"CHECK mixture ESS at T = 1 equals the seed's 0.937 (0.01): {verdict(abs(mix[:, i1, 3].mean() - 0.937) < 0.01)}"
      f'   {mix[:, i1, 3].mean():.4f}')
print(f"CHECK exact dF(T = 2) = 0 (1e-10): {verdict(abs(bg.exact(beta=0.5)['dF']) < 1e-10)}")
print(f'T1 mixture, T <= 1.4: >= {CRIT_T}/50 within +-2 and |<z>| < {BAND50:.2f} at every T (prediction): '
      f'{verdict((cov_mix[lo] >= CRIT_T).all() and (abs(mix[:, lo, 2].mean(0)) < BAND50).all())}'
      f'   coverage {cov_mix[lo].min()}-{cov_mix[lo].max()}, <z> {mix[:, lo, 2].mean(0).min():+.2f} to {mix[:, lo, 2].mean(0).max():+.2f}')
i25 = list(T).index(2.5)
print(f'T2 mixture: <z> > +{BAND50:.2f} at T = 2.5 (prediction): {verdict(mix[:, i25, 2].mean() > BAND50)}'
      f'   {mix[:, i25, 2].mean():+.2f}')
print(f'T3 T* in [2.00, 2.05] and above 2 by more than 2 bootstrap errors (prediction): '
      f'{verdict(2.0 <= Tstar <= 2.05 and (Tstar - 2) > 2 * Tstar_err)}   {Tstar:.4f} +- {Tstar_err:.4f}')
i05 = list(T).index(0.5)
hi = T >= 1.5 - 1e-9
low = T <= 0.8 + 1e-9
print(f'T4 pure flow: >= {CRIT_T}/50 at T = 0.5 and < {CRIT_T}/50 at every T >= 1.5; ESS above the mixture at T <= 0.8 '
      f'(prediction): {verdict(cov_pure[i05] >= CRIT_T and (cov_pure[hi] < CRIT_T).all() and (pure[:, low, 3].mean(0) > mix[:, low, 3].mean(0)).all())}'
      f'   cov at 0.5: {cov_pure[i05]}, cov at T>=1.5: {cov_pure[hi].min()}-{cov_pure[hi].max()}')

print('\nB. Coverage over 100 sampling seeds: runs whose +-2 sigma interval contains the exact value')
names = ['pure flow', 'fixed Gaussian', 'latent t5', 'adapted Gaussian']
C = {d: np.load(CACHE / f'coverage_d{d}.npz') for d in (2, 4, 8, 16, 32)}
for col, lab in ((0, 'ln Z'), (1, 'Delta F')):
    print(f'\n{lab:8}' + ''.join(f'{n:>18}' for n in names))
    for d in C:
        print(f'd = {d:<4}' + ''.join(f"{int((abs(C[d][n][:, col]) < 2).sum()):>10d}  <z>{C[d][n][:, col].mean():+5.2f}"
                                      for n in names))

ok = True
for d in C:
    s = np.load(CACHE / f'study_d{d}.npz'); f = np.load(CACHE / f'followup_d{d}.npz')
    for n, ref in (('pure flow', s['pure flow']), ('fixed Gaussian', s['fixed Gaussian']), ('latent t5', s['latent t5']),
                   ('adapted Gaussian', f['adapted'])):
        ok &= np.allclose(C[d][n][:10], ref, rtol=1e-9, atol=1e-12)
print(f'\nCHECK seeds 100-109 reproduce the saved study rows (rel 1e-9): {verdict(ok)}')
cov = {(d, n, c): int((abs(C[d][n][:, c]) < 2).sum()) for d in C for n in names for c in (0, 1)}
c1 = all(cov[(d, n, 1)] >= CRIT_C for d in (2, 4, 8, 16) for n in ('fixed Gaussian', 'adapted Gaussian')) and \
    all(cov[(32, n, 1)] < CRIT_C for n in names)
print(f'C1 dF: fixed and adapted >= 90 at d <= 16; all < 90 at d = 32 (prediction): {verdict(c1)}')
print(f"C2 ln Z: pure flow < 90 at every d (prediction): {verdict(all(cov[(d, 'pure flow', 0)] < CRIT_C for d in C))}")
c3 = all(cov[(d, n, 0)] >= CRIT_C for d in (2, 4) for n in ('fixed Gaussian', 'adapted Gaussian')) and \
    all(70 <= cov[(d, 'adapted Gaussian', 0)] < CRIT_C for d in (8, 16)) and \
    all(cov[(d, 'fixed Gaussian', 0)] < CRIT_C for d in (8, 16))
print(f'C3 ln Z: fixed, adapted >= 90 at d = 2, 4; adapted 70-89 and fixed < 90 at d = 8, 16 (prediction): {verdict(c3)}')
print(f"C4 ln Z: latent t5 < 90 at every d >= 8 (prediction): {verdict(all(cov[(d, 'latent t5', 0)] < CRIT_C for d in (8, 16, 32)))}")
