# Demographic stochasticity in continuous-trait dynamics
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [1. Exact jump process on a PSPM transport
  mesh](#1-exact-jump-process-on-a-pspm-transport-mesh)
- [2. Chemical Langevin SDE for the same
  PSPM](#2-chemical-langevin-sde-for-the-same-pspm)
- [3. Continuous IPM generator: exact jumps and CLE
  SDE](#3-continuous-ipm-generator-exact-jumps-and-cle-sde)
- [Summary](#summary)

## Overview

`ContinuousStatePopulationDynamics.jl` provides two complementary routes
for **demographic stochasticity** on continuous-trait meshes, built on
the shared reaction IR in `StructuredPopulationCore.jl`:

1.  **Exact continuous-time Markov jump processes** via
    `to_demographic_reactions`, `solve(prob, Demographic())`, and
    `demographic_ensemble` — Gillespie’s direct method on bin counts
    $N_i = h \, n_i$ (exact integer counts, suited to small populations
    and extinction risk);
2.  **Chemical Langevin equations (SDEs)** via `to_sde_problem` — a
    diffusion approximation in density coordinates $n_i$ whose drift
    matches `to_ode_problem` and whose demographic noise scales cleanly
    with bin width $h$ so total abundance variance is mesh-invariant.

Both routes work on `ContinuousIPMProblem` and `PSPMIPMProblem`.

## Setup

``` julia
using ContinuousStatePopulationDynamics
using StructuredPopulationCore
using OrdinaryDiffEq
using StochasticDiffEq
using Plots
using Random
using Statistics
```

## 1. Exact jump process on a PSPM transport mesh

Consider individuals growing along trait $z \in [0, 1]$ at rate
$g(z) = 0.25 (1 - z)$, dying at constant rate $\mu = 0.15$, and
recruiting at the lower boundary with flux $b = 3.0$ individuals per
unit time.

For `solve(prob::PSPMIPMProblem, Demographic())`, the initial bin counts
$N_i(0) = h \, n_i(0)$ must be integers. Here we choose a 10-bin mesh
($h = 0.1$) starting with 15 individuals in the smallest size class
($n_1(0) =
15 / h = 150$).

``` julia
dom = ContinuousDomain(0.0, 1.0, 10)
h = step_size(dom)
zs = meshpoints(dom)

# Initial bin counts: 15 newborns in bin 1, converted to density n0 = N0 / h
N0 = zeros(10)
N0[1] = 15.0
n0 = N0 ./ h

prob_pspm = PSPMIPMProblem(
    dom, n0, (0.0, 10.0);
    velocity = z -> 0.25 .* (1.0 .- z),
    mortality = 0.15,
    boundary_lower = 3.0,
    discretization = FixedMeshUpwind(),
)

# Inspect the automatically generated reaction system
rx_sys = to_demographic_reactions(prob_pspm)
println("Mesh bins: ", n_states(dom), ", h = ", h,
        ", generated reactions: ", length(rx_sys.reactions))

# Deterministic ODE total abundance: N(t) = ∑ h * n_i(t)
sol_ode = solve(to_ode_problem(prob_pspm), Tsit5(); saveat = 0.5)
ode_totals = [sum(u) * h for u in sol_ode.u]

# Exact jump-process ensemble (200 replicates)
totals_jump, sols_jump = demographic_ensemble(
    prob_pspm; n_reps = 200, saveat = 0.5, rng = MersenneTwister(101)
)
jump_mean = vec(mean(totals_jump; dims = 2))
jump_sd   = vec(std(totals_jump; dims = 2))

println("At t = 10.0:")
println("  Deterministic total N:  ", round(ode_totals[end]; digits = 2))
println("  Jump ensemble mean N:   ", round(jump_mean[end]; digits = 2),
        " (SD = ", round(jump_sd[end]; digits = 2), ")")
```

    Mesh bins: 10, h = 0.1, generated reactions: 21
    At t = 10.0:
      Deterministic total N:  18.88
      Jump ensemble mean N:   19.1 (SD = 4.28)

## 2. Chemical Langevin SDE for the same PSPM

Lowering the same `PSPMIPMProblem` via `to_sde_problem` produces a SciML
`SDEProblem` in density coordinates $n_i(t)$ with diagonal demographic
noise. We simulate an ensemble of 200 Euler–Maruyama trajectories and
compare total abundance $\sum_i h \, n_i(t)$ with both the deterministic
ODE and the exact jump ensemble.

``` julia
sde_pspm = to_sde_problem(prob_pspm)
rng_sde = MersenneTwister(202)
n_reps_sde = 200
tgrid = sols_jump[1].t
totals_sde = Matrix{Float64}(undef, length(tgrid), n_reps_sde)

for r in 1:n_reps_sde
    # Draw an independent noise trajectory per replicate
    s = solve(sde_pspm, EM(); dt = 0.02, saveat = tgrid,
              seed = rand(rng_sde, UInt32))
    for k in eachindex(tgrid)
        totals_sde[k, r] = sum(max.(s.u[k], 0.0)) * h
    end
end

sde_mean = vec(mean(totals_sde; dims = 2))
sde_sd   = vec(std(totals_sde; dims = 2))
println("CLE SDE at t = 10.0: mean N = ", round(sde_mean[end]; digits = 2),
        " (SD = ", round(sde_sd[end]; digits = 2), ")")
```

    CLE SDE at t = 10.0: mean N = 19.36 (SD = 4.26)

``` julia
p = plot(tgrid, totals_jump[:, 1:20]; color = :steelblue, alpha = 0.2,
         label = false, xlabel = "Time", ylabel = "Total abundance N(t)",
         title = "PSPM demographic stochasticity: Jump vs. CLE SDE vs. ODE")
plot!(p, tgrid, jump_mean; color = :navy, lw = 2.5, label = "Exact jump mean")
plot!(p, tgrid, sde_mean; color = :darkorange, lw = 2.5, ls = :dot,
      label = "CLE SDE mean")
plot!(p, sol_ode.t, ode_totals; color = :crimson, lw = 2.0, ls = :dash,
      label = "Deterministic ODE")
p
```

![](04_demographic_stochasticity_files/figure-commonmark/cell-5-output-1.svg)

## 3. Continuous IPM generator: exact jumps and CLE SDE

`ContinuousIPMProblem` supports the same two demographic-stochasticity
APIs: `solve(prob, Demographic())` / `demographic_ensemble` for exact
CTMC counts, and `to_sde_problem` for the multi-channel chemical
Langevin SDE.

``` julia
dom_ipm = ContinuousDomain(0.0, 4.0, 5)
# Simple 5-bin continuous-time growth-mortality-recruitment generator
G = [
    -0.55  0.00  0.00  0.15  0.30
     0.35 -0.45  0.00  0.00  0.00
     0.00  0.30 -0.40  0.00  0.00
     0.00  0.00  0.25 -0.35  0.00
     0.00  0.00  0.00  0.20 -0.25
]
u0_ipm = [20.0, 15.0, 10.0, 8.0, 5.0]
prob_ipm = ContinuousIPMProblem(G, dom_ipm, u0_ipm, (0.0, 12.0))

sol_ipm_ode  = solve(prob_ipm, Tsit5(); saveat = 1.0)
ipm_totals, _ = demographic_ensemble(
    prob_ipm; n_reps = 150, saveat = 1.0, rng = MersenneTwister(303)
)
sde_ipm = to_sde_problem(prob_ipm)
sol_ipm_sde = solve(sde_ipm, EM(); dt = 0.02, saveat = 1.0, seed = 404)

println("ContinuousIPMProblem at t = 12.0:")
println("  ODE total:           ", round(sum(sol_ipm_ode.u[end]); digits = 2))
println("  Jump ensemble mean:  ", round(mean(ipm_totals[end, :]); digits = 2))
println("  Single CLE SDE draw: ", round(sum(max.(sol_ipm_sde.u[end], 0.0)); digits = 2))
```

    ContinuousIPMProblem at t = 12.0:
      ODE total:           18.09
      Jump ensemble mean:  18.25
      Single CLE SDE draw: 24.59

## Summary

- `to_demographic_reactions` translates a `ContinuousIPMProblem` or
  `PSPMIPMProblem` into a `DemographicReactionSystem`.
- `solve(prob, Demographic())` and `demographic_ensemble` realize exact
  Gillespie jump trajectories (in integer bin counts $N_i = h \, n_i$
  for PSPMs).
- `to_sde_problem` lowers either problem type to a chemical Langevin
  `SDEProblem` for SciML stochastic solvers (`StochasticDiffEq.jl`),
  with mesh-consistent variance scaling on `PSPMIPMProblem`.
