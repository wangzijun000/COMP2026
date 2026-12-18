"""Second follow-up (Extension_Plan.md, 2026-12-18 04:40): temperature transfer of the 2D flow, and coverage of the
error bars over 100 sampling seeds. Uses the cached flows and the samplers of bg_ext.py.

Results: ext_results/tsweep.npz and ext_results/coverage_d{d}.npz. Run:  python run_more.py [nproc]
"""
import sys
import time
from multiprocessing import Pool

import numpy as np

TS = np.round(np.arange(0.5, 2.5001, 0.1), 2)
T_SEEDS = list(range(300, 350))
T_SAMPLERS = ['pure flow', 'fixed Gaussian']
T_COLS = ['dF', 'dF_err', 'z_dF', 'ess', 'z_lnZ']
C_SEEDS = list(range(100, 200))
C_SAMPLERS = ['pure flow', 'fixed Gaussian', 'latent t5', 'adapted Gaussian']
DIMS = (2, 4, 8, 16, 32)


def _setup():
    import torch
    import bg_ext  # noqa: F401  (sets float64 and 3 threads)
    torch.set_num_threads(1)


def tsweep_task(args):
    """Rows (seed, T, column) for one sampler: the same samples reweighted to every T."""
    name, seeds = args
    _setup()
    import torch
    import bg
    import flows
    import bg_ext as be
    f = be.get_flows([2], verbose=False)[2]
    eps = 0.0 if name == 'pure flow' else be.EPS
    exact = {T: bg.exact(beta=1 / T) for T in TS}
    out = []
    for s in seeds:
        r, lw1 = flows.reweight(f, be.N_SAMPLES, eps=eps, seed=s)  # log w at T = 1
        E = bg.energy(torch.from_numpy(r)).numpy()
        inB = r[:, 0] > 0
        rows = []
        for T in TS:
            lw = lw1 + E * (1 - 1 / T)  # -E/T - log q
            e = bg.estimates(lw, inB, beta=1 / T)
            ex = exact[T]
            rows.append([e['dF'], e['dF_err'], (e['dF'] - ex['dF']) / e['dF_err'], e['ess'],
                         (e['lnZ'] - ex['lnZ']) / e['lnZ_err']])
        out.append(rows)
    return ('T', name, seeds, np.array(out))


def cov_task(args):
    """bg_ext.study_rows for one (d, sampler) and a chunk of sampling seeds."""
    d, name, seeds = args
    _setup()
    import bg_ext as be
    f = be.get_flows([d], verbose=False)[d]
    sampler = {'pure flow': None, 'fixed Gaussian': 'fixed', 'latent t5': be.LatentT(5)}.get(name)
    if name == 'adapted Gaussian':
        sampler = be.SampleGauss(f)
    return ('C', (d, name), seeds, be.study_rows(f, sampler, d, seeds=seeds))


def run(nproc=8):
    tasks = []
    for d in sorted(DIMS, reverse=True):  # largest first
        for name in C_SAMPLERS:
            for k in range(4):
                tasks.append((cov_task, (d, name, C_SEEDS[25 * k:25 * (k + 1)])))
    for name in T_SAMPLERS:
        for k in range(5):
            tasks.append((tsweep_task, (name, T_SEEDS[10 * k:10 * (k + 1)])))
    t0 = time.time()
    res = {}
    with Pool(nproc) as pool:
        handles = [pool.apply_async(fn, (a,)) for fn, a in tasks]
        for i, h in enumerate(handles):
            kind, key, seeds, rows = h.get()
            res.setdefault((kind, key), []).append((seeds[0], rows))
            print(f'  {i + 1}/{len(tasks)} done ({time.time() - t0:.0f} s)', flush=True)
    from bg_ext import CACHE
    tsw = {}
    for name in T_SAMPLERS:
        tsw[name] = np.concatenate([r for _, r in sorted(res[('T', name)], key=lambda t: t[0])])
    np.savez(CACHE / 'tsweep.npz', T=TS, seeds=np.array(T_SEEDS), **tsw)
    for d in DIMS:
        cov = {name: np.concatenate([r for _, r in sorted(res[('C', (d, name))], key=lambda t: t[0])])
               for name in C_SAMPLERS}
        np.savez(CACHE / f'coverage_d{d}.npz', seeds=np.array(C_SEEDS), **cov)
    print(f'all done in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
