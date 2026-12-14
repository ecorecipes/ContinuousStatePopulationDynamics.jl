# PSPM transport on a fixed mesh
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [A simple growth-mortality PSPM](#a-simple-growth-mortality-pspm)
- [PSPM with auxiliary state](#pspm-with-auxiliary-state)
- [`remake` on PSPM problems](#remake-on-pspm-problems)
- [Solver dispatch restrictions](#solver-dispatch-restrictions)
- [Summary](#summary)

## Overview

A **physiologically structured population model (PSPM)** tracks a
continuous distribution $n(z, t)$ over a trait $z$ that evolves in time
according to a transport equation:

$$
\frac{\partial n}{\partial t} = -\frac{\partial}{\partial z}\bigl(g(z, t)\, n\bigr) - \mu(z, t)\, n + s(z, t),
$$

with a boundary influx at the lower edge representing recruitment. CSPD
provides `PSPMIPMProblem` for this class of models, with an upwind
finite-volume discretisation (`FixedMeshUpwind`) on a
`ContinuousDomain`, and lowers to a SciML `ODEProblem` via
`to_ode_problem`.

## Setup

``` julia
using ContinuousStatePopulationDynamics
using StructuredPopulationCore
using OrdinaryDiffEq
using Plots
```

The transport-discretisation type is exposed for dispatch:

``` julia
FixedMeshUpwind() isa AbstractTransportDiscretization
```

    true

## A simple growth-mortality PSPM

Individuals grow at rate `g(z) = 0.2 (1 - z)` (von Bertalanffy-like
slowdown approaching maturity) and die at constant rate `μ = 0.1`.
Recruitment delivers a constant influx of newborns at the lower
boundary:

``` julia
domain = ContinuousDomain(0.0, 1.0, 50)
zs = meshpoints(domain)

velocity = z -> 0.2 .* (1.0 .- z)   # broadcast — matches points-vector branch
mortality = 0.1
boundary_lower = 0.5
n0 = exp.(-((zs .- 0.05) ./ 0.05).^2)

prob = PSPMIPMProblem(domain, n0, (0.0, 10.0);
                      velocity = velocity,
                      mortality = mortality,
                      boundary_lower = boundary_lower,
                      discretization = FixedMeshUpwind())
prob isa AbstractContinuousIPMProblem
```

    true

``` julia
odeprob = to_ode_problem(prob)
sol = solve(odeprob, Tsit5(); saveat = [0.0, 2.0, 5.0, 10.0])

n_pop = length(n0)
densities = [u[1:n_pop] for u in sol.u]
plot(zs, densities; labels = ["t=0" "t=2" "t=5" "t=10"],
     xlabel = "trait z", ylabel = "density",
     title = "PSPM growth + mortality + boundary recruitment")
```

![](03_pspm_transport_files/figure-commonmark/cell-5-output-1.svg)

## PSPM with auxiliary state

A PSPM problem can carry an auxiliary ODE state coupled to the density.
Here the auxiliary variable tracks total population biomass and feeds
back into mortality (logistic-style density dependence):

``` julia
mortality_dd(z, n, aux, p, t) = fill(0.05 + 0.001 * aux[1], length(z))
recruitment_dd(z, n, aux, p, t) = zeros(length(z))
auxiliary_rhs(n, aux, p, t, dom) = [sum(n) - aux[1]]  # exponential filter on biomass

prob_dd = PSPMIPMProblem(domain, n0, (0.0, 10.0);
                          velocity = z -> 0.2 .* (1.0 .- z),
                          mortality = mortality_dd,
                          source = recruitment_dd,
                          boundary_lower = 0.5,
                          aux0 = [sum(n0)],
                          auxiliary_rhs = auxiliary_rhs)

odeprob_dd = to_ode_problem(prob_dd)
sol_dd = solve(odeprob_dd, Tsit5(); saveat = 0.5)

# Slice population vs auxiliary
biomass = [u[end] for u in sol_dd.u]
plot(sol_dd.t, biomass;
     xlabel = "time", ylabel = "auxiliary biomass",
     title = "Auxiliary state coupled to density-dependent mortality",
     legend = false)
```

![](03_pspm_transport_files/figure-commonmark/cell-6-output-1.svg)

## `remake` on PSPM problems

``` julia
prob_long = ContinuousStatePopulationDynamics.remake(prob; tspan = (0.0, 20.0))
prob_long.tspan
```

    (0.0, 20.0)

## Solver dispatch restrictions

PSPM is continuous-time. Discrete iteration and direct eigenanalysis are
not supported and raise `ArgumentError`:

``` julia
try
    solve(prob, DirectIteration())
catch err
    err
end
```

    ArgumentError("DirectIteration is not defined for PSPMIPMProblem; use a SciML ODE algorithm instead.")

``` julia
try
    solve(prob, EigenAnalysis())
catch err
    err
end
```

    ArgumentError("EigenAnalysis is not defined for PSPMIPMProblem; use to_ode_problem or a SciML ODE solve instead.")

## Summary

- `PSPMIPMProblem` carries a domain, initial density, transport closure
  (`velocity`), mortality, optional source/recruitment, boundary influx,
  and optional auxiliary ODE state.
- `FixedMeshUpwind` is the default transport discretisation; an
  `AbstractTransportDiscretization` interface allows future
  alternatives.
- The lowered ODE state is `vcat(n, aux)`; slice the leading
  `n_states(domain)` entries to recover the density.
- This completes the deterministic ODE, DDE, and PSPM transport suite
  across vignettes 01–03; see vignette 04
  (`04_demographic_stochasticity`) for exact mesh-discretized Markov
  jump processes and chemical Langevin SDEs.
