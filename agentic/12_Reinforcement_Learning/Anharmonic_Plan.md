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
