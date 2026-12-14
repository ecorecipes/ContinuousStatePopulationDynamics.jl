# ContinuousStatePopulationDynamics.jl

Continuous-state, continuous-time population dynamics in Julia. This package is
the continuous-time sibling of
[IntegralProjectionModels.jl](https://github.com/ecorecipes/IntegralProjectionModels.jl):
it takes the same continuous-trait state space and lifts it into continuous
time via integro-differential generators, delay generator terms, physiologically
structured population model (PSPM) transport equations, and demographic
stochasticity (exact mesh-discretized Markov jump processes and chemical
Langevin SDEs).

Broader environmental or spatially correlated stochastic semantics remain out
of core scope and are intended to layer on top as downstream packages.

## Features

- **Continuous IPM generators**: `ContinuousIPMProblem` — deterministic
  continuous-time analogue of discrete-time IPM kernels, lowered to ODEs.
- **Delay IPM problems**: `DelayIPMProblem` + `DelayGeneratorTerm` for
  maturation delays in continuous-trait continuous-time systems, lowered to
  DDEs.
- **PSPM / transport**: `PSPMIPMProblem` with pluggable
  `AbstractTransportDiscretization` (currently `FixedMeshUpwind`) for
  physiologically structured population models and advection-driven trait
  dynamics.
- **Demographic stochasticity**: exact mesh-discretized Gillespie jump
  processes (`to_demographic_reactions`, `solve(prob, Demographic())`,
  `demographic_ensemble`, `ContinuousDemographicSolution`) and chemical
  Langevin SDE lowering (`to_sde_problem`) for `ContinuousIPMProblem` and
  `PSPMIPMProblem`.
- **SciML lowering**: `to_ode_problem`, `to_dde_problem`, `to_sde_problem`,
  and `CommonSolve.solve` dispatch into the SciML solver stack.
- **Resilience operators**: `linearise` (from
  [ResilienceCore.jl](https://github.com/ecorecipes/ResilienceCore.jl)) gives the `Generator`
  (with mesh weights), the Jacobian at an equilibrium, or the periodic operator of a problem,
  so that ResilienceCore's stability and resilience metrics apply.
- **Categorical lowering target**:
  [CategoricalPopulationDynamics.jl](https://github.com/ecorecipes/CategoricalPopulationDynamics.jl)
  ships a weakdep extension (`...ContinuousStatePopulationDynamicsExt`) that
  lowers continuous-trait continuous-time categorical specifications to
  `ContinuousIPMProblem` / `PSPMIPMProblem` here, rather than through the legacy
  IPM path. The extension is hosted in that package; nothing extra is required
  here.

## Vignettes

- [`01_introduction`](vignettes/01_introduction/01_introduction.md) — continuous-time IPM generator problems and ODE lowering.
- [`02_delay_continuous`](vignettes/02_delay_continuous/02_delay_continuous.md) — delay-generator continuous-trait dynamics and DDE lowering.
- [`03_pspm_transport`](vignettes/03_pspm_transport/03_pspm_transport.md) — fixed-mesh upwind PSPM transport and coupled auxiliary state.
- [`04_demographic_stochasticity`](vignettes/04_demographic_stochasticity/04_demographic_stochasticity.md) — exact mesh-discretized Gillespie jump processes and chemical Langevin SDEs.

## Installation

This package is not yet registered in the Julia General registry. Install
directly from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/ecorecipes/ContinuousStatePopulationDynamics.jl")
```

## Related

- [StructuredPopulationCore.jl](https://github.com/ecorecipes/StructuredPopulationCore.jl)
  — shared abstractions (continuous domains, state/time semantics)
- [MatrixProjectionModels.jl](https://github.com/ecorecipes/MatrixProjectionModels.jl)
  — discrete-stage, discrete-time matrix projection models
- [IntegralProjectionModels.jl](https://github.com/ecorecipes/IntegralProjectionModels.jl)
  — continuous-state, discrete-time integral projection models
- [FiniteStatePopulationDynamics.jl](https://github.com/ecorecipes/FiniteStatePopulationDynamics.jl)
  — finite-state continuous-time dynamics
- [CategoricalPopulationDynamics.jl](https://github.com/ecorecipes/CategoricalPopulationDynamics.jl)
  — compositional categorical front-end that lowers to the continuous-state
  backend
- [PhysiologicallyBasedDemographicModels.jl](https://github.com/ecorecipes/PhysiologicallyBasedDemographicModels.jl)
  — application-level package that exercises the continuous-time backend on
  published PBDM models as exactness oracles
