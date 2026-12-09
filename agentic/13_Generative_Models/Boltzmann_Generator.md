# Boltzmann Generators: Crossing a Free-Energy Barrier with a Normalizing Flow

## The Problem

A particle in a double-well potential spends almost all of its time in one well. To
estimate the free-energy difference $\Delta F$ between the wells, a Langevin or
molecular-dynamics simulation has to cross the barrier many times. Kramers' theory says
the waiting time between crossings grows like $e^{\beta \Delta E^\ddagger}$. For a
barrier of $8\,k_BT$ that is thousands of relaxation times, so a short simulation reports
whatever well it started in.

A **Boltzmann generator** (Noé, Olsson, Köhler and Wu, *Science* 365, eaaw1147 (2019))
takes a different route. It learns an invertible map $\mathbf r = f_\theta(\mathbf z)$
that sends a standard Gaussian latent vector $\mathbf z$ to a configuration $\mathbf r$,
with the goal that $\mathbf r$ follows the Boltzmann distribution
$p(\mathbf r) \propto e^{-\beta E(\mathbf r)}$. Because $f_\theta$ is invertible, the
change-of-variables formula gives the **exact** density $q_\theta(\mathbf r)$ of every
sample. That has two consequences:

1. The flow can be trained from the energy alone, with no data, by minimizing the
   reverse KL divergence. The loss is a variational free energy, and it is an upper bound
   on the true one.
2. Every sample can be reweighted by $w = e^{-\beta E(\mathbf r)}/q_\theta(\mathbf r)$. An imperfect flow
   then still gives unbiased averages, $\ln Z$ and $\Delta F$. The imperfection only
   costs variance.

The manual notebook built a VAE. A VAE's decoder is stochastic and not invertible, so it
only gives a lower bound on $\log q$ and cannot be reweighted exactly. The flow here is
the generative model that can.

The test system is two-dimensional, so every number the flow produces has an exact
counterpart from one-dimensional quadrature. There is one twist: the well that is
higher in energy is wider in the second coordinate, so it is favored by entropy, and
$\Delta F \neq \Delta E$. The flow has to get the entropy right, not just find the
minima.

## Goal

1. Build the potential, its exact free energies, and a Langevin baseline that gets stuck.
2. Build a RealNVP flow and verify that it is a correctly normalized density.
3. Train it on the energy alone (reverse KL) and watch it **mode-collapse** into one well,
   with a converged loss that you can predict exactly.
4. Train it on Langevin data alone (forward KL). The data have the wrong ratio between
   the wells, and reweighting fixes that.
5. Combine the two losses into a Boltzmann generator, and recover $\ln Z$ and $\Delta F$
   within honest error bars. *Honest* is the hard part: check on the grid whether the
   importance weights have finite variance at all.
6. Use the same flow as the proposal of an exact MCMC chain (independence Metropolis).
7. Add harmonic solvent modes up to $d = 16$, where no grid is possible but $Z$ is still
   exact, and see what the dimension does to the ESS and to the honesty of the error
   bars.

## The Setup

**Notation.** $\mathbf r = (x, y)$ is the position of the particle in the plane. $x$ is
the coordinate along which the double well sits, and $y$ is the transverse coordinate.
$\mathbf z = (z_1, z_2)$ is the flow's latent vector, drawn from $\mathcal N(0, I_2)$. It
is the generator's random input and has no physical meaning. The flow maps
$\mathbf z \mapsto \mathbf r$, so both are 2D, but $z_1$ is not "the $x$ part" of
anything: the coupling layers mix both latent components into both coordinates.
$p(\mathbf r)$ is the target Boltzmann density. $q_\theta(\mathbf r)$ is the density of
what the flow generates.

**Units.** $k_BT = 1$ ($\beta = 1$ unless a temperature scan says otherwise), friction
$\gamma = 1$.

**Potential.**
$$
E(x, y) = a\,(x^2 - 1)^2 + c\, s(x) + \tfrac12\, e^{-\lambda s(x)}\, y^2,
\qquad s(x) = \tanh x,
$$
with $a = 8$, $c = 1$, $\lambda = 1$. The switch $s(x)$ is $\approx -1$ in the left well
and $\approx +1$ in the right well. Both the energy tilt and the stiffness in $y$ depend
on $x$ only through $s$. The stiffness $\kappa(x) = e^{-\lambda s(x)}$ is bounded between
$e^{-1}$ and $e^{1}$. This boundedness matters for finite importance-sampling variance;
see Step 5.

| | well A ($x<0$) | well B ($x>0$) |
|---|---|---|
| minimum | $x = -1.006$, $E = -0.763$ | $x = 0.993$, $E = +0.760$ |
| barrier seen from the well | $8.76$ | $7.24$ |
| $y$ stiffness $\kappa$ | 2.15 (narrow) | 0.47 (wide) |

So B is higher by $\Delta E = 1.523$ but wider in $y$ by a factor
$\sqrt{2.15/0.47} \approx 2.1$. The wells are *defined* as A $= \{x<0\}$ and
B $= \{x>0\}$.

**The exact side.** At fixed $x$ the distribution of $y$ is Gaussian with variance
$e^{\lambda s(x)}/\beta$. Integrating it out gives
$$
Z = \int dx\; e^{-\beta[a(x^2-1)^2 + c\,s(x)]}\,\sqrt{2\pi\, e^{\lambda s(x)}/\beta},
$$
a one-dimensional integral, so $\ln Z$, $\ln Z_A$, $\ln Z_B$ and
$\Delta F = -T\ln(Z_B/Z_A)$ come from 1D quadrature. The marginal free energy of $x$ is
$$
F(x) = a(x^2-1)^2 + \big(c - \tfrac{\lambda T}{2}\big)\, s(x).
$$
Entropy acts as an extra tilt. At $T^* = 2c/\lambda = 2$ the tilt vanishes, $F(x)$ is
even, and $\Delta F = 0$ **exactly**. Expanding around the minima gives the estimate
$\Delta F \approx (2c - \lambda T)\tanh 1$.

| $T$ | $\ln Z$ | $\ln Z_A$ | $\Delta F$ | $p_B$ | $(2c-\lambda T)\tanh 1$ |
|---|---|---|---|---|---|
| 0.5 | 0.309227 | 0.210033 | 1.13034 | 0.09443 | 1.14239 |
| **1** | **0.547471** | **0.158561** | **0.74366** | **0.32220** | 0.76159 |
| 2 | 1.211940 | 0.518792 | 0.00000 | 0.50000 | 0 |
| 3 | 1.657441 | 0.843167 | −0.68745 | 0.55704 | −0.76159 |

The 2D trapezoid grid on $[-2.5, 2.5]\times[-12, 12]$ (1001 × 2401 points) reproduces
the 1D $\ln Z$ to $5\times 10^{-12}$. Because the problem is 2D, **both $p$ and the
flow's $q$ can be evaluated on that grid**. That gives exact $\int q$, $\mathrm{KL}(q\|p)$,
$\mathrm{KL}(p\|q)$ and $\int p^2/q$ for any trained flow. Use this; it is the point of
working in 2D.

**Langevin baseline.** Overdamped Euler–Maruyama,
$x \leftarrow x - \partial_x E\,\Delta t + \sqrt{2\Delta t/\beta}\,\xi$, likewise for
$y$, with $\Delta t = 10^{-3}$ and the analytic force
$$
-\partial_x E = -\big[4ax(x^2-1) + c\,s' - \tfrac12\lambda\, s'\, e^{-\lambda s} y^2\big],
\quad s' = 1 - s^2,
\qquad
-\partial_y E = -e^{-\lambda s} y .
$$
Vectorize over walkers. In our smoke run, of 1000 walkers started at $(-1, 0)$, 4.9%
had ever visited $x>0$ by $t = 20$ (20 000 steps). The exact $p_B$ is 0.322.

**The flow (RealNVP).** Prior $\mathbf z \sim \mathcal N(0, I_2)$. $K = 8$ affine
coupling layers with alternating masks. Each layer takes a 2-vector
$\mathbf u = (u_1, u_2)$, keeps one component $u_i$, and transforms the other,
$u_j \to u_j\, e^{s(u_i)} + t(u_i)$. That is invertible, and its log-determinant is just
$s(u_i)$. The first layer's input is $\mathbf z$ and the last layer's output is
$\mathbf r$. The conditioner is an MLP with two hidden layers of width 32 and tanh
activations. Its last layer is zero-initialized, so the flow starts as the identity.
Soft-clamp the scale, $s \to 2\tanh(s/2)$. The density is
$\log q(\mathbf r) = \log \mathcal N(f^{-1}(\mathbf r)) + \log|\det \partial f^{-1}/\partial \mathbf r|$.
Write it yourself in torch, about 40 lines.

**Losses.**
- *Forward KL (maximum likelihood), needs data:*
  $\mathcal L_{\rm ML} = -\mathbb E_{\mathbf r\sim\text{data}}[\log q(\mathbf r)]$.
- *Reverse KL, needs only the energy:*
  $\mathcal L_{\rm KL} = \mathbb E_{\mathbf z}\big[\beta E(f(\mathbf z)) + \log q(f(\mathbf z))\big] = \beta F_q$.
  Since $\mathrm{KL}(q\|p) = \beta F_q + \ln Z \ge 0$, the loss is an upper bound,
  $\beta F_q \ge -\ln Z$. The gradient flows through $f$ by reparameterization. Compare
  last week's REINFORCE, which needed the score-function trick because the environment
  was not differentiable.

**Reweighting.** For $\mathbf r_i \sim q$, $w_i = e^{-\beta E(\mathbf r_i)}/q(\mathbf r_i)$. Then
$\hat Z = \frac1n\sum w_i$ (unbiased, since $\mathbb E_q[w] = Z$),
$\Delta \hat F = -T\ln\big(\sum_{\mathbf r_i\in B} w_i / \sum_{\mathbf r_i\in A} w_i\big)$, and
$\mathrm{ESS}/n = (\sum w)^2 / (n\sum w^2)$. As $n\to\infty$ the ESS fraction tends to
$1/\int p^2/q$. That limit is computable on the grid, and it is **infinite** when the
weights have infinite variance.

## Natural Steps

1. **Exact side and Langevin baseline.**
   - CHECK the 1D-quadrature $\ln Z$ against the 2D grid (agreement better than
     $10^{-8}$).
   - CHECK $\Delta F(T^*=2) = 0$ to quadrature precision. CHECK that the estimate
     $(2c-\lambda T)\tanh 1$ is within 0.03 of the exact $\Delta F$ at $T=1$ (it is off
     by 0.018).
   - CHECK the analytic force against torch autograd at random points.
   - CHECK Langevin statistics inside well A against the exact conditional averages
     $\langle x\rangle_A = -0.97686$ and $\langle y^2\rangle_A = 0.47537$, within Monte
     Carlo error plus the $O(\Delta t)$ Euler bias. Say which dominates.
   - CHECK that with the barrier lowered to $a = 1$, Langevin from well A reaches the
     exact $p_B$. Then show that at $a = 8$ it does not: plot $p_B(t)$ for walkers started
     in A and for walkers started in B. The two curves only meet after a time that grows
     like $e^{\beta \Delta E^\ddagger}$.

2. **The flow and its exact checks.**
   - CHECK $f^{-1}(f(\mathbf z)) = \mathbf z$ to $10^{-10}$ (float64).
   - CHECK the summed log-determinant against $\log|\det J|$ from
     `torch.autograd.functional.jacobian`, at random points.
   - CHECK $\int q\,dx\,dy = 1$ on the grid, for a flow with *randomly perturbed* weights
     and not just the identity.

3. **Training by energy alone (reverse KL).**
   - Train from the identity initialization (1500 steps, batch 512, Adam at
     $2\times10^{-3}$ with cosine decay). Ours collapsed into the deeper well A, with a
     grid mass in B of $3\times10^{-6}$.
   - CHECK $\beta F_q \ge -\ln Z$ at every logged step.
   - **The mode-collapse prediction.** If $q$ equals $p$ restricted to A, then
     $\beta F_q = -\ln Z_A$ and $\mathrm{KL}(q\|p) = \ln(Z/Z_A) = 0.38891$. CHECK both:
     the converged loss against $-\ln Z_A = -0.15856$ (ours was $-0.15766 \pm 0.00010$),
     and the grid $\mathrm{KL}(q\|p)$ against 0.38891 (ours was 0.38992). The grid
     $\mathrm{KL}(p\|q)$ is 12.1.
   - Explain why it collapses. The expectation in $\mathcal L_{\rm KL}$ is over
     $\mathbf r \sim q$, so a region where $q$ has no mass contributes nothing to the loss or to
     its gradient. The grid $\mathrm{KL}(p\|q)$ of this flow is huge, which is the other
     direction noticing what this one ignores.

4. **Training by data alone (forward KL).**
   - Data: 500 Langevin walkers started in each well, burned in, sampled every 20 steps.
     The data are about 50/50 between A and B, while the true $p_B$ is 0.322.
   - The trained flow (2000 steps) reproduces the data's ratio. Ours had a data fraction
     of 0.495 in B and a grid $q_B$ of 0.500. Without reweighting its $\Delta F$ is
     $-0.002$, which is wrong.
   - Reweight. CHECK that $\Delta\hat F$ moves to within 0.03 of exact; ours gave
     $0.7442 \pm 0.0046$. Use a tolerance here, not $\sigma$: Step 5 shows that this error
     bar cannot be trusted. Even with perfect in-well shapes, the wrong well masses cap
     the ESS. By Cauchy–Schwarz inside each well, $\int p^2/q \ge p_A^2/q_A + p_B^2/q_B$,
     which gives 0.887 here, against a sample ESS of 0.854.

5. **The Boltzmann generator, and are the error bars honest?**
   - Start from the ML flow and fine-tune it with the reverse KL alone (1500 steps). Both
     wells now have samples, so the KL gradient moves mass between them instead of
     collapsing. CHECK that $q_B$ moves at least halfway to $p_B$ and that both grid KLs
     drop. Ours went $q_B$: 0.500 → 0.325, $\mathrm{KL}(q\|p)$: 0.135 → 0.022, and
     $\mathrm{KL}(p\|q)$: 0.092 → 0.037.
   - **Finite variance.** Compute $\int p^2/q$ on the grid for $|y| < 8, 12, 16$. For
     every pure flow it diverges. Ours, for the ML flow, gave $10^{6}$, $10^{25}$ and
     $10^{56}$. The flow's tails at large $|y|$ are narrower than $p$'s by more than
     $\sqrt 2$, in regions no sample ever visits. The sample ESS still looks healthy. On
     an earlier version of the potential, with an unbounded $y$ stiffness, the same thing
     happened, and $\ln\hat Z$ and $\Delta\hat F$ came out about $2.5\sigma$ low.
   - The fix is *defensive importance sampling*. Sample from
     $q_{\rm mix} = (1-\varepsilon)\,q_\theta + \varepsilon\,\mathcal N(0, 2^2 I)$, with
     $\varepsilon = 0.05$. Its weights are bounded by those of the broad Gaussian, whose
     $y$ variance 4 exceeds half of $p$'s largest $y$ variance $e^{1}$, so
     $\int p^2/q_{\rm mix}$ is finite. CHECK that it is independent of the $y$-range (ours
     was 1.06730 at every range, so ESS$_\infty$ = 0.937), and that the sample ESS matches
     it (ours 0.937).
   - **z-score test.** Repeat the estimate with 10 seeds of $2\times10^5$ samples. CHECK
     that the mixture's z-scores have mean 0 within $3/\sqrt{10}$. Ours had mean +0.19 for
     $\ln Z$ and −0.25 for $\Delta F$. The pure flow had a $\ln Z$ mean of −1.64, and its
     sample ESS ranged from 0.27 to 0.93.
   - Final, at $4\times10^5$ samples with the mixture:

     | flow | $\ln\hat Z$ | $\Delta\hat F$ | ESS |
     |---|---|---|---|
     | exact | 0.54747 | 0.74366 | |
     | reverse KL only (Step 3) | 0.5521 ± 0.0102 | 0.729 ± 0.033 | 0.034 |
     | forward KL only (Step 4) | 0.54854 ± 0.00062 | 0.7486 ± 0.0031 | 0.826 |
     | Boltzmann generator | 0.54778 ± 0.00047 | 0.7467 ± 0.0041 | 0.935 |

     CHECK the Boltzmann generator within $3\sigma$; ours was +0.65σ and +0.75σ. With the
     mixture, even the collapsed flow is unbiased. It just has an ESS of 3%.
   - Plot the reweighted free-energy profile $F(x)$ against the exact one.

6. **The same flow as an MCMC proposal.** Use $q_{\rm mix}$ as the proposal of an
   independence Metropolis chain, accepting with $\min(1, w'/w)$. CHECK $\Delta F$ from
   counting the wells along the chain within $3\sigma$, with batch means over the chain.
   Compare the acceptance rate with the ESS, and count how often the chain switches
   wells. Ours, with $4\times10^5$ proposals: acceptance 0.903 against an ESS of 0.937,
   158 198 switches between wells, and $\Delta F = 0.7397 \pm 0.0037$ ($-1.07\sigma$).
   Reweighting the same proposals gave $0.7406 \pm 0.0034$.

7. **Beyond the grid.** Add $d-2$ harmonic solvent modes $\tfrac12\sum k_i r_i^2$, with
   $k_i$ log-spaced from 1/4 to 4, for $d = 4, 8, 16$. $\Delta F$ is unchanged, and
   $\ln Z$ gains $\sum\tfrac12\ln(2\pi/\beta k_i)$. Train with the same budget, with the
   solvent part of the data drawn from its exact Gaussian. Run the 10-seed z-score study
   at each $d$, for the mixture and for the pure flow. CHECK that the mixture's
   $\Delta F$ z-scores have mean 0 within $3/\sqrt{10}$ at every $d$. Ours (means over
   10 seeds):

   | $d$ | ESS (mixture) | $\Delta F$ error | $z(\Delta F)$ | $z(\ln Z)$, mixture | $z(\ln Z)$, pure flow |
   |---|---|---|---|---|---|
   | 2 | 0.937 | 0.0050 | −0.25 | +0.19 | −1.64 |
   | 4 | 0.856 | 0.0051 | −0.54 | −0.22 | −1.26 |
   | 8 | 0.772 | 0.0059 | −0.26 | −0.76 | −1.87 |
   | 16 | 0.480 | 0.0086 | +0.52 | −0.78 | −2.13 |

   $\Delta F$, a ratio over the same samples, stays honest everywhere. The pure flow's
   $\ln\hat Z$ is low at every $d$, outside the honest band of $\pm 0.95$. The mixture
   keeps it inside but drifts low. At $d=16$ the pure flow's sample ESS (0.61) is higher
   than the mixture's, because it never sees the large weights. The dimension study
   takes about two minutes.

## Push Harder

- **Entropy against energy.** Train at $T = 1$ and reweight to other temperatures with
  $w = e^{-\beta' E}/q$. Watch the ESS fall as $T'$ moves away from 1. Compare
  $\Delta F(T)$ with the exact curve, including the zero crossing at $T^* = 2$, where the
  higher-energy well starts to win.
- **Barrier height.** Scan $a \in \{2, 4, 6, 8, 10\}$. The Langevin error on $\Delta F$
  at fixed cost should grow like $e^{\beta\Delta E^\ddagger}$, while the Boltzmann
  generator's should stay roughly flat.
- **Kramers.** At $a = 4$, measure the Langevin crossing rate and compare it with
  Kramers' overdamped formula along the $x$ direction.
- **Cost.** Compare Langevin and the Boltzmann generator at equal numbers of energy
  evaluations, counting training, using the error on $\Delta F$ as the figure of merit.
- **Better insurance in high $d$.** The broad-Gaussian mixture weakens as $d$ grows.
  Try a defensive component that is the flow itself with an inflated latent,
  $\mathbf z \sim \mathcal N(0, s^2 I)$ with $s \approx 1.5$, so its density is still
  exact and its tails are wider by construction.
- **Spline couplings.** Replace the affine coupling by a rational-quadratic spline and
  see whether the filaments across the barrier, and the infinite variance, go away.
- **KL during training.** Track the grid $\mathrm{KL}(q\|p)$ and $\mathrm{KL}(p\|q)$
  through training for all three loss choices. That shows which direction each loss
  controls.

## Out of Scope

- Real molecules, internal-coordinate transforms and equivariant flows. Those are what
  Noé et al. needed for proteins, and they would take the whole session.
- Spline or continuous-time flows, unless RealNVP turns out unable to separate the
  wells.
- Flow libraries (`nflows`, `bgflow`, `normflows`). Write the coupling layer yourself.
- Diffusion models and VAEs. Neither gives an exact $\log q$, and the reweighting needs
  one.

## Deliverables and Constraints

- **Layout.** Follow the previous sessions' layout.
  - `bg.py` holds the potential (with optional solvent modes), the analytic force, the
    exact quadrature side, the 2D grid and its exact integrals, the Langevin integrator,
    the reweighting estimators (with batch-mean error bars and ESS), and the independence
    Metropolis chain.
  - `flows.py` holds the RealNVP flow, the two losses, the training loop, and the
    defensive mixture.
  - Fast checks go in a pytest `test_bg.py`, which runs well under a minute: the 1D
    quadrature against the 2D grid, the analytic force against autograd, invertibility,
    log-det against autograd, $\int q = 1$, $\mathbb E_q[w] = Z$ for a fixed untrained
    flow, and the defensive-mixture density integrating to 1.
  - `build_nb.py` writes and executes `Boltzmann_Generator.ipynb`, with the printed
    `CHECK ... PASS/FAIL` lines in the notebook.
  - A `.gitignore` in the folder tracks only this `.md` and the `.ipynb`.
- **Notebook order.** Open with a markdown cell that states the potential and the table
  of exact values. Then follow the steps. A summary-of-checks cell always comes last.
- **Libraries.** numpy, matplotlib and torch, with torch on the CPU in float64. scipy is
  allowed in the tests for cross-checks.
- **Seeds.** Fix all seeds. Monte Carlo CHECKs compare against their own error bars, and
  training CHECKs use relative criteria. The notebook says which kind each CHECK is.
- **Run time.** About four minutes for the whole notebook. Steps 1–5 take about 95 s,
  and the dimension study takes most of the rest. Each training run costs 4–8 ms per step
  at batch 512 in 2D, so keep the budgets to a few thousand steps.
- **Build incrementally.** Grow `build_nb.py` one section at a time, and rebuild as each
  section lands.
- **Session length.** About 100 minutes. Steps 1–5 are the core. Steps 6–7 answer the
  two obvious objections: that this is only reweighting, and that a grid would do the
  same job in 2D.
