# Extension plan: snapshots after a quench

Written 2026-12-18, 00:01, before any extension code was run. Every number below comes from symmetry arguments or
from hand calculation on paper. None of it has been seen in a computer.

The seed ended with "quench dynamics: snapshots after a sudden change of $h$" in its list of next steps. Prepare the
ground state at $h_0$, switch the field suddenly to $h_1$, evolve exactly, and take $z$-basis snapshots of $\psi(t)$.
Two questions:

- **A. PCA out of equilibrium.** Which of the seed's exact statements survive when the state is not an eigenstate?
- **B. A dynamical quantum phase transition (DQPT) read off snapshots.** Start from the cat state at $h_0=0$. The
  fraction of snapshots that are fully polarized is the Loschmidt echo, whose rate function has cusps in the
  thermodynamic limit. How much of that can a chain of $L\le14$ and $10^4$ shots show?

Conventions: $J=1$, $H=-\sum Z_iZ_{i+1}-h\sum X_i$, periodic, even $L$ only.

## Derivations done before writing this

- **Symmetries.** $H_1$ commutes with the translation $T$, the reflection $R$ and the global flip $P=\prod X_i$. The
  initial state is invariant under all three, so $\psi(t)$ is too. Then $|\psi(t)(s)|^2$ is invariant under cyclic
  shifts, reflections and $s\to-s$. So $\langle Z_i\rangle(t)=0$, $\mathrm{Tr}\,C=L$, $C_{ij}(t)=G(i-j,t)$ is circulant
  and symmetric, its eigenvectors are Fourier modes, its eigenvalues are $S(k,t)$ with $S(k)=S(-k)$, and
  $\mathrm{EVR}_1(t)=\max_k S(k,t)/L$. This equals $\langle m^2\rangle(t)$ exactly whenever $k=0$ is the top mode.
- **Polarized snapshots = echo.** $\psi_0=(|{\Uparrow}\rangle+|{\Downarrow}\rangle)/\sqrt2$ and $P\psi(t)=\psi(t)$, so
  $a\equiv\langle{\Uparrow}|\psi(t)\rangle=\langle{\Uparrow}|P\psi(t)\rangle=\langle{\Downarrow}|\psi(t)\rangle$. Then
  $\langle\psi_0|\psi(t)\rangle=\sqrt2\,a$ and $|\langle\psi_0|\psi(t)\rangle|^2=2|a|^2=P(\Uparrow)+P(\Downarrow)$.
- **Closed form.** Jordan–Wigner with Bogoliubov angle $\theta_k(h)$, $\tan2\theta_k=\sin k/(h-\cos k)$, and
  single-particle energy $\varepsilon_k=2\sqrt{1+h_1^2-2h_1\cos k}$ (so that $E_0=-\tfrac12\sum_k\varepsilon_k$ matches
  `tfim.free_fermion_energy`). With $\Delta\theta_k=\theta_k(h_1)-\theta_k(h_0)$,
  $$\mathcal L(t)=\prod_{k>0}\big|\cos^2\Delta\theta_k+\sin^2\Delta\theta_k\,e^{-2i\varepsilon_kt}\big|^2
  =\prod_{k>0}\big[1-\sin^2 2\Delta\theta_k\,\sin^2\varepsilon_kt\big],$$
  $$\sin2\Delta\theta_k=\frac{(h_1-h_0)\sin k}{\sqrt{1+h_0^2-2h_0\cos k}\,\sqrt{1+h_1^2-2h_1\cos k}},$$
  which for $h_0=0$ is $h_1\sin k/\sqrt{1+h_1^2-2h_1\cos k}$. Sanity check done on paper: for $h_1\to\infty$ it gives
  $\prod_{k>0}[1-\sin^2k\,\sin^2 2h_1t]$, whose short-time limit $1-Lh_1^2t^2$ matches the exact
  $|\cos^L h_1t+(i\sin h_1t)^L|^2$. Momenta: the even sector should be antiperiodic, $k=(2n+1)\pi/L$, $L/2$ positive
  values.
- **Cusps.** A factor vanishes when $\sin^22\Delta\theta_{k^*}=1$ and $\sin^2\varepsilon_{k^*}t=1$. The first needs
  $\cos k^*=(1+h_0h_1)/(h_0+h_1)$, which is in $[-1,1]$ only for a quench across $h_c=1$. For $h_0=0$:
  $\cos k^*=1/h_1$, $\varepsilon_{k^*}=2\sqrt{h_1^2-1}$, $t^*_n=(2n+1)\pi/(4\sqrt{h_1^2-1})$.
- **Kink size.** Near $k^*$ and $t^*_n$, $1-\sin^22\Delta\theta\sin^2\varepsilon t\approx A\,\delta k^2+(B\,\delta k+C\tau)^2$
  with $A=h_1^2\sin^2k^*/\varepsilon_{k^*}^2\cdot4$, $B=\varepsilon'_{k^*}t^*_n$, $C=\varepsilon_{k^*}$. Integrating the
  logarithm over $\delta k$ gives a non-analytic part $-C|\tau|\sqrt A/(A+B^2)$ in
  $\lambda=-\frac1{2\pi}\int_0^\pi\ln(\cdot)\,dk$. So $\lambda_\infty$ has a cusp pointing up, with a slope jump of
  $-2C\sqrt A/(A+B^2)$.

## Choosing the quench (estimate before choosing)

With $M$ shots the echo is measurable if $M\mathcal L\gtrsim10$, so at $L=14$ and $M=10^4$ I need
$\lambda\lesssim\ln(10^3)/14\approx0.49$, with margin. Hand quadrature of $\lambda_\infty(t^*_0)$, 13–20 points in $k$
with the log singularity at $k^*$ integrated analytically:

| $h_1$ | $k^*$ | $t^*_0$ | $\lambda_\infty(t^*_0)$ (hand) | expected polarized shots in $10^4$ at $L=14$ |
|---|---|---|---|---|
| $\infty$ | $\pi/2$ | $\pi/4h_1$ | $\ln2=0.69$ (exact) | 0.6 |
| 2 | $60^\circ$ | 0.453 | 0.55 | 5 |
| 1.5 | $48.2^\circ$ | 0.702 | 0.43 | 25 |
| **1.25** | $36.9^\circ$ | $\pi/3$ | **0.335** | 90 |

**Choice: $h_0=0\to h_1=1.25$.** Then $\sqrt{h_1^2-1}=3/4$, $\varepsilon_{k^*}=3/2$, and $t^*_n=(2n+1)\pi/3=1.047,\ 3.142,\
5.236$. The kink parameters are $A=1$, $B=2t^*_n$, $C=1.5$, so the slope jumps are $0.557$ at $t^*_0$, $0.074$ at
$t^*_1$ and $0.027$ at $t^*_2$: only the first cusp is strong.

**Control: $h_0=0\to h_1=0.5$** (within the ferromagnet). Then $\max_k\sin^22\Delta\theta_k=h_1^2=0.25$, every factor is
at least $0.75$, and $\lambda_\infty(t)\le-\frac1{2\pi}\int_0^\pi\ln(1-\sin^22\Delta\theta_k)\,dk\approx0.069$ (hand),
analytic in $t$.

**What finite $L$ can and cannot show (expectation).** The finite-$L$ echo is a product of $L/2$ factors, smooth in $t$.
It only develops a deep dip when some allowed $k_n$ is close to $k^*=36.9^\circ$. The nearest allowed momenta are
$30^\circ$ ($L=6$), $22.5^\circ$ ($L=8$), $18^\circ/54^\circ$ ($L=10$), $45^\circ$ ($L=12$) and $38.6^\circ$ ($L=14$). So
$L=14$ should overshoot $\lambda_\infty$ near $t^*_0$ (hand: $\lambda_{14}(t^*_0)\approx0.45$, echo $\approx0.0018$) and
$L=8,10$ should undershoot. The fastest quasiparticles move at $v=d\varepsilon/dk\le2$, so revivals limit a ring of $L$
to $t\lesssim L/2v=L/4$, which is 3.5 at $L=14$: $t^*_1$ and $t^*_2$ are out of reach of ED, and they are weak anyway. The
closed form, once verified against ED, can be evaluated for any $L$ and shows the approach to $\lambda_\infty$.

## Steps and what verifies each one

1. **Module `quench.py`.** Initial states (cat built directly; projected ground state otherwise), exact evolution with
   `expm_multiply` on the full $2^L$ space over a time grid, closed-form echo (finite $L$, either momentum set) and
   $\lambda_\infty$ by quadrature, snapshots via `tfim.snapshots`.
   *Verify:* norm conserved to $10^{-10}$; $\langle H_1\rangle$ conserved to $10^{-10}$; `expm_multiply` agrees with
   dense `expm` at $L=8$ to $10^{-12}$; $\langle P\rangle=1$ throughout.
2. **Part A, PCA after a quench**, $L=12$: ferromagnet → paramagnet (cat → $h_1=1.25$, shared with part B) and
   paramagnet → ferromagnet ($h_0=2\to h_1=0.5$), $t\in[0,6]$, 31 snapshot times, $M=5000$.
   *Verify:* circulant $C$, $\langle Z_i\rangle=0$, PCA of exact $C$ = $S(k,t)$, all to $10^{-12}$; snapshot $S(k,t)$ and
   $\mathrm{EVR}_1$ against exact within shot noise.
3. **Part B, the echo.** $L=6,\dots,14$, $t\in[0,6]$, exact on a grid of 601 times, snapshots at 61 times with
   $M=10^4$ each.
   *Verify:* $P(\Uparrow)+P(\Downarrow)=$ ED echo; closed form = ED; snapshot estimate within binomial errors.
4. **Part B, the thermodynamic limit.** $\lambda_\infty(t)$ by adaptive quadrature; one-sided slopes at $t^*_n$;
   closed form at $L=50\dots1000$; the within-ferromagnet control.
5. Figures, then the page.

## Predictions (written before running)

Part A:

- **A1 (exact).** At every time, for both quenches: $C(t)$ circulant, $\langle Z_i\rangle=0$, and PCA of the exact $C$
  returns $S(k,t)$, all to $10^{-12}$.
- **A2 (exact, short time).** For the cat quench, $G(r,t)=1-4h_1^2t^2+O(t^4)$ for every $r\ne0$, so
  $\langle m^2\rangle(t)=1-4h_1^2(1-1/L)\,t^2+O(t^4)$.
- **A3.** Paramagnet → ferromagnet: $k=0$ is the top mode at every sampled time, and $\langle m^2\rangle(t)$ stays above
  its initial value for all $t>0$. (On paper, $\ddot G(1)|_{t=0}=+8h_1$ from the $|{+}\rangle^{\otimes L}$ limit:
  ferromagnetic correlations build.)
- **A4.** Ferromagnet → paramagnet: whenever a mode other than $k=0$ is on top, the spectrum is nearly flat,
  $\mathrm{EVR}_1<2/L$. (In the $h_1\to\infty$ limit $S(0)-S(k\ne0)=L\cos^2 2h_1t\ge0$.)
- **A5.** Ferromagnet → paramagnet: the first local minimum of $\langle m^2\rangle(t)$ at $L=12$ lies within 20% of
  $t^*_0=1.047$. Reason: Calabrese, Essler and Fagotti found that after a quench from the ordered phase the order
  parameter oscillates with a factor $1+\cos(2\varepsilon_{k^*}t+\alpha)$, with the same $k^*$ as the DQPT.
- **A6.** Snapshot $\mathrm{EVR}_1$ matches the exact value within shot noise: $\chi^2/\text{dof}<1.5$ for each quench.

Part B:

- **B1 (exact).** $P(\Uparrow)+P(\Downarrow)$ equals the ED echo to $10^{-12}$ at every $t$ and $L$.
- **B2.** The closed form with antiperiodic momenta equals the ED echo to $10^{-10}$ for $L=6,\dots,14$, for $h_1=1.25$
  and $0.5$. With periodic momenta ($k=2\pi n/L$) it misses by more than $10^{-3}$.
- **B3.** Snapshot echo against exact over all $(L,t)$: $\chi^2/\text{dof}$ in $[0.75,1.25]$.
- **B4.** $\lambda_\infty(t^*_0)$ lies in $[0.28,0.39]$ (hand value 0.335).
- **B5.** The one-sided slopes of $\lambda_\infty$ jump by $-0.557$ at $t^*_0$ and $-0.074$ at $t^*_1$, each within 10%.
- **B6.** The cusp at $t^*_0$ is the maximum of $\lambda_\infty$ on $[0.5,1.5]$, located within one grid step (0.001).
- **B7.** Measurability: at $L=14$ the exact echo stays at or above $10^{-3}$ on $t\in[0,1.5]$.
- **B8.** Finite size near the first cusp: $\max_{[0.8,1.3]}\lambda_{14}>\lambda_\infty(t^*_0)+0.05$ (overshoot), and
  $\max_{[0.8,1.3]}\lambda_{10}<\lambda_\infty(t^*_0)$ (undershoot).
- **B9.** Early times converge: $|\lambda_{14}-\lambda_\infty|<10^{-3}$ for $t\le t^*_0/2$.
- **B10.** The closed form at $L=1000$ is within 0.02 of $\lambda_\infty$ on the whole window $[0,6]$.
- **B11.** Control ($h_1=0.5$): $\max_t\lambda_\infty<0.069$ and no kink: the one-sided slope difference is below
  $10^{-3}$ everywhere on the grid.
- **B12.** The dephased limit $\lambda_\infty(t\to\infty)=\frac1{2\pi}\int_0^\pi-2\ln\big[\tfrac12(1+\sqrt{1-\sin^22\Delta\theta_k})\big]dk$
  is $0.22$ within 10% (hand quadrature).

## After the first build (added 2026-12-18, 00:09)

The first full build gave 27 of 33 checks passing. One failure was a bug, not a result: at $t^*_1$ the slope came back
NaN, because $1-\sin^22\Delta\theta\,\sin^2\varepsilon t$ was rounded below zero next to $k^*$. I rewrote the factor as
$\cos^22\Delta\theta+\sin^22\Delta\theta\cos^2\varepsilon t$; the prediction itself is unchanged.

Before writing anything below I had seen the failed checks and one exploratory table at $L=8$–14: the first minimum of
$G(L/2,t)$ after the cat quench, and when and at which $k$ a non-zero mode takes over after the $2\to0.5$ quench. These
follow-ups are explanations of failures, not predictions, and the notebook labels them that way. Where a follow-up has a
threshold, it reuses the one from the failed prediction.

- **A3 failed** (paramagnet → ferromagnet): from $t\approx1.8$ the $k=\pm2\pi/L$ pair is on top, and $\langle m^2\rangle$
  falls below its initial value. $G(r,t)$ turns negative at $r\ge3$. *Follow-up:* the time at which $G(4,t)$ first turns
  negative is the same at $L=8,10,12,14$ to within 5% (a bulk effect, not a ring effect), and the winning mode is the
  smallest non-zero $|k|$ at $L=8,10,12$.
- **A5 failed** by a hair (first minimum of $\langle m^2\rangle$ at 0.83, 21% from $t^*_0$). My reason was about the
  order parameter, which is the long-distance correlator, while $\langle m^2\rangle$ averages $G(r)$ over all $r$ and is
  dominated by short distances. *Follow-up:* the first minimum of $G(L/2,t)$ lies within 20% of $t^*_0$ at $L=12$ and 14.
- **A6 failed** for the paramagnet → ferromagnet quench ($\chi^2/\text{dof}=2.86$). When a $\pm k$ pair is on top, the
  sample $\lambda_1$ is the larger of two noisy estimates of the same number, so it is biased up. *Follow-up:* the
  unbiased estimator $\langle q_{k_1}\rangle/L$ gives $\chi^2/\text{dof}<1.5$.
- **B7 failed** (minimum echo at $L=14$ is $3.1\times10^{-4}$, at $t=1.01$). My hand estimate was taken at $t^*_0$ itself,
  where the echo is 0.0017 (closed form; 0.00185 at the nearest grid point, $t=1.05$). The deeper dip comes from the single factor $k=3\pi/14$, whose floor is
  $\cos^22\Delta\theta_k=8.5\times10^{-4}$, reached at $t=\pi/2\varepsilon_k=1.007$. *Follow-up:* the $L=14$ minimum
  sits at $\pi/2\varepsilon_{3\pi/14}$ within one grid step (0.01).

One thing I should record: B7's failure did not come as a surprise at the first build. A smoke test of the module, run
after the predictions above were written and before the notebook builder existed, already printed the $L=14$ minimum
echo of $3.1\times10^{-4}$. I left the prediction as written.

## Outcome (added 2026-12-18, 00:18)

Final notebook: 38 checks, 33 pass. The five failures are the predictions A3 (two checks), A5, A6 (paramagnet →
ferromagnet) and B7. The five follow-up checks pass. Rebuilding from the cache takes about a minute.

## Follow-up after the portfolio review (added 2026-12-18, 06:50)

While I was reorganizing the portfolio page, a review with another assistant pointed out a tension. The cusp sharpens
only at large $L$, but the echo that shows it falls as $e^{-L\lambda}$. The same review computed $10/\mathcal L_L(t^*_0)$,
the mean number of shots that gives ten fully polarized ones, from `quench.echo_L` for $L=14$, 20, 32, 50 and 100.
Section C of the notebook reproduces that table, compares the growth with $e^{L\lambda_\infty(t^*_0)}$, and plots the
cost against $L$. This is a computation, not a prediction. Its two checks were written after the numbers had been seen,
and the notebook labels them as follow-ups. Final notebook: 40 checks, 35 pass; the five failures are the same
predictions as before.
