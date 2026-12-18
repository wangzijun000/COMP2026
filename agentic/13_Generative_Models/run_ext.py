"""Populate ext_results/ for BG_Extension.ipynb: the seed's flows at d = 2..32 and the dimension study.
Run from this folder with 3 threads: OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python run_ext.py"""
import time
import bg_ext as be

DIMS = [2, 4, 8, 16, 32]
t0 = time.time()
fl = be.get_flows(DIMS)
be.get_study(DIMS, fl)
print(f'done in {time.time() - t0:.0f} s')
be.get_followup(DIMS, fl)  # follow-up sampler, added after the first study (Extension_Plan.md, 00:10)
print(f'follow-up done in {time.time() - t0:.0f} s')
