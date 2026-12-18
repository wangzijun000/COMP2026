# Extension plan: dragging the bead through non-harmonic traps

Written 2026-12-17, 22:15, before any of the code below was run.

The question comes from Jim after the 12/8 talk: what happens to the trap-dragging results when the potential is not
harmonic? Same MDP as the seed (N = 20 held values, t_f = 2, Δλ = 5, forced final jump, reward −w_k). The trap only
translates, U(x − λ), so ΔF = 0 still holds and all the work is still dissipated.

## Two families, both reducing to the seed

- **Stiff:** U(y) = y²/2 + α y⁴/4. Reduces to the seed at α = 0.
- **Soft (force-saturating):** U(y) = s² log cosh(y/s). The force is −s tanh(y/s), which is linear for |y| ≪ s and
  saturates at s. A real optical trap behaves like this beyond its linear range. Reduces to the seed as s → ∞.

## Steps and what verifies each one

1. **Answer key on a grid.** Fokker–Planck in the lab frame on a fixed x grid, discretized as a master equation with
   Scharfetter–Gummel rates. Those rates obey detailed balance with e^{−U} exactly, and they stay bounded where the
   force is large. Between jumps, multiply by expm(QΔt). A jump changes U at fixed x, so its mean work is a sum over
   the grid, with no interpolation. The whole map u → ⟨W⟩ is differentiable in torch.
   *Verify:* Q p_eq = 0; at α = 0 the grid reproduces the exact harmonic ⟨W⟩ of the ramp and of u* (to 1e-3); halving h
   barely changes ⟨W⟩.
2. **Optimal open-loop protocol.** Minimize the grid ⟨W⟩ over u ∈ R^20 with L-BFGS, starting from the harmonic u*.
   *Verify:* at α = 0 it returns u* (max |Δu| < 0.01). Langevin Monte Carlo agrees with the grid ⟨W⟩ of the optimum
   (3σ).
3. **Cost of the wrong model.** Run the harmonic u* in each non-harmonic trap and compare its cost with that trap's own
   optimum.
4. **REINFORCE in each trap.** Same agent as the seed, now with a Langevin simulator, graded against the grid answer
   key. *Verify:* each seed reaches at least 95% of the saving over constant speed.
5. *(If time.)* **Feedback.** For any translated trap the decision does not depend on λ_prev, so the optimal feedback
   policy is a 1D dynamic program on the x grid. Then compare it with the best linear feedback policy.

## Predictions (written before running)

- **The ramp is universal.** In a steady drag at speed v the mean force on the bead is exactly γv, whatever the
  potential, so the dissipation rate is v². The potential only enters through the transients at the two ends.
- **Mean-field estimate:** ⟨W⟩ ≈ m_f²/t_f + U(Δλ − m_f), where m_f is where the bead is left at t_f.
  - The stiff trap makes leaving the bead behind more expensive. So it should drag the bead further (larger m_f, a
    steeper ramp), and its optimal work should go up with α.
  - The soft trap has linear tails, so the final jump is cheap. It should leave the bead further behind, and its work
    should go down as s falls.
- **The jumps survive in both families**, because the reasons for them (instant acceleration, free relaxation after
  t_f) do not depend on the potential. Non-Gaussian bead distributions need reshaping at the ends, so expect extra
  structure there (overshoots), not just a clean jump.
- **REINFORCE still works.** It never used the harmonic structure, only the work samples. Expect ≥ 95% of the saving,
  at roughly the seed's sample cost.

## Step 5 in detail: feedback (added 2026-12-17, 23:10, before any feedback code was run)

The open-loop steps above are done. Notebook: 22 of 23 checks pass; the failed one is the jump prediction.

**Why a 1D dynamic program is enough.** Regroup the work of one episode:
W = Σ_k [U(x_{k−1} − λ_k) − U(x_k − λ_k)] + U(x_N − Δλ) − U(x_0). The previous trap position λ_{k−1} has dropped
out, so the decision at step k needs only x_{k−1}. For any translated trap, the cost-to-go Φ obeys
Φ_N(x) = U(x − Δλ), Φ_{k−1}(x) = min_u { U(x − u) + E[ −U(x' − u) + Φ_k(x') | x, u ] }, and
W_fb = E_eq[Φ_0(x_0) − U(x_0)].

**Method.** One transition matrix T = expm(Q Δt) in the trap's frame (the same Scharfetter–Gummel generator), because a
translated trap only shifts it. Lab positions x and trap positions u live on the same lattice of spacing h, so every
expectation is a matrix product and the minimum over u is exact among lattice positions. A forward evaluator propagates
the bead density under any feedback law u_k(x); a law off the lattice is a mixture of the two neighbouring lattice
positions, so the evaluator is exact for that randomized policy and can never beat the DP. That makes "best linear
feedback ≥ DP" an exact inequality on the grid, not a hope.

*Verify:* in the harmonic trap the DP reproduces the seed's Bellman values (W_fb = 5.4697 at t_f = 2, −1.035 at
t_f = 8) after extrapolation in h; halving h changes W_fb by little; the DP never does worse than the open-loop optimum;
Langevin simulation of the DP policy agrees with W_fb (3σ) in a stiff and a soft trap.

**Predictions (written before running).**
- **Information is worth more in a soft trap.** Measuring the bead and moving the trap onto it recovers about ⟨U⟩_eq per
  measurement. By quadrature ⟨U⟩_eq = 0.415 at α = 0.3, 0.367 at α = 1 and 0.693 at s = 1, against 0.5 harmonic. So the
  value of information W*_N − W_fb should be ordered stiff < harmonic (0.783) < soft.
- **Information engine.** W_fb crosses zero at t_f = 6.54 in the harmonic trap. It should cross earlier in soft traps and
  later in stiff ones.
- **Fully relaxed limit** (t_f → ∞ at N = 20). Each of the N + 1 terms −U(x_k − λ_k) gives −⟨U⟩_eq, and the steering
  moves are small (about Δλ/21), where every trap is harmonic. So W_∞ ≈ −8.08 − 21(⟨U⟩_eq − ½): about −6.3 at
  α = 0.3, −5.3 at α = 1, −12.1 at s = 1. Expect this to be right to within 10%.
- **The optimal law is no longer linear, but linear feedback is nearly as good:** at least 90% of the feedback gain
  in every trap.
- **Certainty equivalence breaks.** In the harmonic trap the feedback law, evaluated at the mean open-loop path, returns
  the open-loop optimum exactly. In the strongest traps (α = 1, s = 1) expect a visible gap, more than 0.05 somewhere.
- *(Added 23:18, while the feedback REINFORCE runs were in progress and before any of their results were seen.)*
  **The seed's feedback agent still works in the stiff trap** (α = 0.3, linear law in x, started from the open-loop
  optimum): each seed reaches at least 95% of the feedback gain W*_N − W_fb.
