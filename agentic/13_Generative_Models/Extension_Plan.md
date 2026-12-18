# Extension plan: a defensive component adapted to the flow

Written 2026-12-18, 00:00, before any of the code below was run. The only numbers used so far are the seed
notebook's printed outputs and the pen-and-paper estimates written out below.

## The question

The seed showed that every pure flow has infinite-variance importance weights: its Gaussian tails in $y$ are too
narrow. A 5% defensive mixture with a fixed broad Gaussian $\mathcal N(0, 2^2 I)$ fixes this in 2D (ESS 0.937, honest
z-scores). In higher $d$, with the same training budget, the pure flow's $\ln\hat Z$ is 1.3–2$\sigma$ low at every $d$,
and the fixed mixture keeps $\ln Z$ inside the honest band but drifts low ($-0.76$, $-0.78$ at $d = 8, 16$) while its
ESS halves (0.480 at $d=16$).

Can a defensive component that is adapted to the flow keep $\ln Z$ honest in high dimension without the ESS loss of
the fixed broad Gaussian?

## The samplers

All mixtures use $\varepsilon = 0.05$ and the seed's flows, trained with the seed's recipe and budget.

| name | proposal | density |
|---|---|---|
| pure flow | $\mathbf r = f(\mathbf z)$, $\mathbf z\sim\mathcal N(0,I)$ | $q_f$ |
| fixed (seed) | $(1-\varepsilon)\,q_f + \varepsilon\,\mathcal N(\mathbf r; 0, 2^2 I)$ | needs $f^{-1}$ |
| latent Gaussian, $\tau = 2$ and $\tau = 4$ | $\mathbf z \sim (1-\varepsilon)\mathcal N(0,I) + \varepsilon\,\mathcal N(0,\tau^2 I)$, $\mathbf r = f(\mathbf z)$ | $\log q = \log[(1-\varepsilon)\mathcal N(\mathbf z) + \varepsilon\,\mathcal N_\tau(\mathbf z)] - \log\lvert\det\partial f/\partial\mathbf z\rvert$ |
| latent Student-t, $\nu = 5$ | as above with $\varepsilon\, t_\nu(\mathbf z)$, a multivariate t with unit scale | same form |

The latent mixtures need no inverse pass: the sampled $\mathbf z$ and the forward log-determinant give $\log q$ exactly.

**Change from the suggested approach, and why.** The brief suggests a latent Gaussian with one or two values of
$\tau$. I keep that ($\tau = 2, 4$) and add a latent Student-t, for the following reason.

*Does the latent Gaussian bound the weights?* Each coupling has $|s| < 2$ and a bounded shift $t$ (the conditioner
ends in tanh units and a linear layer), so $\log|\det J|$ is bounded and $|\mathbf z| \le C|\mathbf r| + D$. Along a
vertical ray at fixed $x$ the map is asymptotically linear: the conditioner inputs either stay bounded or saturate, so
$|f^{-1}(x, y)|^2 \to g(x,\pm)\,y^2$ as $y \to \pm\infty$. Then $q_\tau \sim e^{-g y^2/2\tau^2}$ while
$p^2 \sim e^{-\kappa(x) y^2}$, with $\kappa(x) = e^{-\tanh x}$, and $\int p^2/q$ converges along that ray if and only if
$$\tau > \tau_c = \max_x \sqrt{g(x)/2\kappa(x)} .$$
A flow whose tails matched $p$ ($g = \kappa$) would need only $\tau > 1/\sqrt2$, so any $\tau \ge 1$. The softest
solvent mode ($k = 1/4$, variance 4) gives the same $1/\sqrt2$ for a flow that learned its width. So the $y$ direction
is the binding one, and what matters is how badly the trained flow extrapolates there.

*Estimate of $\tau_c$ for the seed's Boltzmann-generator flow.* The seed's grid gave $\int p^2/q = 6\times10^{121}$
($\approx e^{280}$) already at $|y| < 8$, and an overflow ($> e^{709}$) at $|y| < 12$. So the growth exponent
$g/2 - \kappa$ is about 4.4–5 at the dominant $x$. Then $\tau_c^2 = 1 + (g/2-\kappa)/\kappa$, which is about
$1.7^2$ if the dominant $x$ is in the stiff well A ($\kappa = 2.15$), $2.3^2$ at the barrier ($\kappa = 1$), $3.2^2$ in
well B ($\kappa = 0.47$) and $3.5^2$ at the grid edge $x = 2.2$ ($\kappa = 0.38$).

*Why a single $\tau$ has a problem in high $d$.* Relative to the flow, the widened component's density in the flow's
bulk ($|\mathbf z|^2 \approx d$) is $\tau^{-d} e^{d(1-1/\tau^2)/2}$. For the fixed Gaussian the same ratio, taken
against $p$ in $p$'s bulk, comes from the exact moments. Typical values (exponential of the mean log ratio):

| $d$ | fixed $\mathcal N(0,4I)$ | latent $\tau=2$ | latent $\tau=3$ | latent $\tau=4$ | latent $t_5$ |
|---|---|---|---|---|---|
| 2 | 0.12 | 0.53 | 0.27 | 0.16 | 0.94 |
| 8 | 0.012 | 0.078 | 0.0053 | 0.00065 | 0.81 |
| 16 | 0.00065 | 0.0062 | 3e-5 | 4e-7 | 0.69 |
| 32 | 2e-6 | 4e-5 | 8e-10 | 2e-13 | 0.55 |

A $\tau$ large enough for the far tails ($\tau > \tau_c \approx 2$–3) almost never lands near the flow's bulk in
16 dimensions. Then the regions just outside the bulk, where the flow is thin, are covered only by a vanishing density,
and the weights there are bounded but enormous. A multivariate t is a continuous mixture of scales. Its density near
the bulk stays within a factor of 2 of the flow's up to $d = 32$, and its tails are polynomial, so after an
asymptotically affine flow $q_t$ decays polynomially and $p/q_t$ is bounded **for any $g$**. There is no threshold to
meet. I expect the t to be the sampler that answers the question, and the latent Gaussian to show why a single scale
is not enough.

## Steps and what verifies each one

1. **Reproduce the seed's flows.** Same data (Langevin, `default_rng(6)`), same torch RNG states, same training calls,
   with 3 threads instead of the seed's default. Cache the state_dicts in `ext_results/`.
   *Verify:* the $d=2$ flow's grid $\int p^2/q_{\rm mix}$ (fixed mixture, $|y|<16$) equals the seed's 1.06730499
   (rel $10^{-6}$); the fixed mixture's mean sample ESS at each $d$ matches the seed's table within 0.01. If threading
   changes the round-off and training drifts, say so and use the reproduced flows for every sampler alike.
2. **Latent mixture densities.** *Verify:* $\log q$ from the sampled $\mathbf z$ equals $\log q$ through $f^{-1}$ at the
   same points ($10^{-10}$); the grid mass of $q$ in a box equals the fraction of samples landing in it (MC, 3$\sigma$),
   for $\tau = 4$ and for the t; the t sampler's $\langle|\mathbf z|^2\rangle = d\nu/(\nu-2)$ (MC, 3$\sigma$).
3. **Tail analysis of the $d=2$ flow.** Compute $g(x,\pm) = |f^{-1}(x,y)|^2/y^2$ at $|y| = 50$ and 100 on
   $x\in[-2.2, 2.2]$, and $\tau_c$ from it.
4. **Grid test.** $\int p^2/q$ for $|y| < 8, 12, 16, 24$ for the pure flow, the fixed mixture, the t mixture, and a
   latent-Gaussian scan $\tau \in \{1.5, 2, 2.5, 3, 4, 6\}$. The scan tests the threshold formula directly.
5. **Tail-index diagnostic without a grid.** The Pareto $\hat k$ of the largest weights (Zhang–Stephens fit, as in
   PSIS). $\hat k > 0.5$ signals infinite variance. *Verify:* on synthetic samples it returns $k = 0.7$ within 0.05 for a
   Pareto tail and $|k| < 0.05$ for an exponential tail.
6. **Dimension study.** Five samplers × $d \in \{2, 4, 8, 16\}$ × 10 seeds × $2\times10^5$ samples, z-scores of
   $\ln Z$ and $\Delta F$ against exact, sample ESS and $\hat k$. Also probe $\tau_c(d)$ of each flow along $y$ rays and
   along each solvent axis (a lower bound on the true $\tau_c$, since only some directions are probed).
7. *(If cheap.)* $d = 32$, if training at $d = 32$ takes under two minutes.

## Predictions (written before running)

1. **Asymptotically affine.** For the $d=2$ flow, $|f^{-1}(x,y)|/|y|$ changes by less than 2% between $|y| = 50$ and
   100, at every $x$ in $[-2.2, 2.2]$ and both signs of $y$.
2. **The threshold.** $\tau_c$ of the $d=2$ flow lies between 1.7 and 3.5. My best guess is 2.5–3.
3. **The threshold formula decides convergence.** In the grid scan, every $\tau \ge 1.15\,\tau_c$ gives the same
   $\int p^2/q$ for $|y|<16$ and $|y|<24$ (rel $10^{-6}$), and every $\tau \le 0.85\,\tau_c$ grows by more than a factor
   10 from $|y|<16$ to $|y|<24$.
4. **$\tau = 2$ is not enough in 2D**: its $\int p^2/q$ diverges (follows from my best guess in 2).
5. **The t in 2D.** $\int p^2/q_t$ converges (same for $|y|<16$ and $|y|<24$, rel $10^{-6}$), and its
   $\mathrm{ESS}_\infty = 1/\int p^2/q$ is within 0.02 of the fixed mixture's 0.937. In 2D the fixed Gaussian already
   covers the tails well (0.12 of $p$'s density in the bulk), so there is little to gain.
6. **Honest $\ln Z$ in high $d$ (the main prediction).** For the t mixture the mean z-score of $\ln\hat Z$ over 10
   seeds lies inside $\pm 3/\sqrt{10} = \pm0.95$ at every $d \in \{2,4,8,16\}$, the pooled mean over all 40 runs lies
   inside $\pm 3/\sqrt{40} = \pm0.47$, and the pooled standard deviation lies between 0.6 and 1.5. The same holds for
   $\Delta F$.
7. **No ESS loss.** The t mixture's mean sample ESS is at least the fixed mixture's at every $d$, and at $d=16$ it is
   higher by at least 0.05.
8. **A single large $\tau$ fails in high $d$.** The $\tau = 4$ mixture is honest in 2D (if $\tau_c < 3.5$) but at $d=16$
   its density near the bulk is $4\times10^{-7}$ of the flow's, so in practice it behaves like the pure flow: mean
   $z(\ln Z)$ below $-0.95$ at $d = 16$.
9. **The tail index sees it without a grid.** Median $\hat k$ over the 10 seeds is above 0.5 for the pure flow and
   below 0.5 for the t mixture, at every $d$.

## Follow-up: adapt in configuration space, not through the map (added 2026-12-18, 00:10)

**What I had seen when writing this.** The reproduction of the seed's flows (bitwise in 2D: grid
$\int p^2/q_{\rm mix} = 1.06730499$; the seed's §7 table exactly), the tail slopes ($\tau_c = 2.29$ in 2D, stable from
$|y| = 50$ to 800, but $|f^{-1}|/|y|$ itself changed by 3.8% from 50 to 100), the probed $\tau_c(d)$ (2.13, 2.88, 3.38,
2.41 for $d = 4$ to 32 along $y$; about 0.73 along the solvent axes), and the full dimension study of the five samplers
at $d = 2$ to 32. **Not yet seen:** the 2D grid scan in $\tau$, the $\hat k$ unit tests with replicates, and anything
about the sampler below.

**What the study showed.** The latent mixtures are no better than the fixed Gaussian, and from $d = 8$ on they
behave like the pure flow (mean $z(\ln Z)$ at $d=8$: $-1.83$ for the t, $-1.74$ for $\tau=4$, $-0.76$ for the fixed
Gaussian). The largest weight in the worst t run at $d = 4$ (ESS 0.004) sits at $y = 4.1$ in well B, only 2.8
standard deviations out, which the flow maps to $|\mathbf z| = 5.8$. Even the t component's density there is 370 times
below $p$. The fixed Gaussian, which knows nothing about the flow, has about $p$'s own density at that point. So the
flow's errors are not only in its far extrapolated tails: it compresses the edge of $p$'s bulk into its own far latent
tail, and any component pushed through the same map inherits that error.

**The follow-up sampler.** A Gaussian in configuration space adapted to the flow's samples:
$\mathcal N(\hat\mu, s^2\,\mathrm{diag}\,\hat\sigma^2)$, with $\hat\mu$, $\hat\sigma^2$ the mean and variances of $10^5$
pure-flow samples (a separate seed, 99), and $s = 2$, $\varepsilon = 0.05$. Its safety does not depend on how the flow
extrapolates. With the flow's $y$ variance near 1, its $y$ variance is about 4, above $p$'s largest conditional
variance $e^{1}$, so the weights are bounded in $y$, as for the seed's $\sigma_0 = 2$. Each solvent mode gets
$s^2 = 4$ times the flow's variance instead of a fixed 4, so stiff modes are no longer 16 times too wide. Near $p$'s
bulk its density relative to $p$ is about $0.73$ per solvent mode, which gives about 0.01 at $d = 16$ against 0.00065
for the fixed Gaussian.

**Predictions for it (written before running it).**
10. In 2D its $\int p^2/q$ converges (same for $|y|<16$ and $|y|<24$, rel $10^{-6}$).
11. Mean $z(\ln Z)$ over 10 seeds inside $\pm0.95$ at every $d \in \{2, 4, 8, 16\}$, and $z(\Delta F)$ too.
12. Mean sample ESS at least the fixed Gaussian's at every $d \le 16$, and higher by at least 0.05 at $d = 16$.
13. At $d = 32$ no sampler here is honest: its mean $z(\ln Z)$ is still below $-0.95$, because its density near $p$'s
    bulk is down to about $10^{-4}$ of $p$'s.
