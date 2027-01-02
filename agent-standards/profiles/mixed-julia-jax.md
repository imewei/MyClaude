## Cross-language Julia / JAX rules

- **MUST NOT** translate implementation patterns mechanically between languages: efficient mutating Julia kernels do not carry over to JAX, and JAX's structured control flow is usually unnecessary in Julia. [MX-01]
- **MUST** run both implementations in at least 64-bit (SC-13; a `BigFloat` reference is allowed) and assert it: JAX with x64 enabled and result dtypes checked, Julia with `Float64` and `ComplexF64` state and parameters. Julia usually defaults to Float64 and JAX to float32, so an unconfigured JAX run compares 32-bit output with 64-bit output and reports the precision gap as disagreement. [MX-02]
- **MUST** drive both implementations from one shared source of equations, parameters, initial conditions, units, and test cases (for example a shared TOML or JSON fixture), not two hand-copied sets. [MX-03]
- **MUST** compare the quantities that matter for the problem (for example trajectories, event times, objectives, gradients, or invariants), sampled at common physical times rather than solver step indices, under tightened tolerances so that discretization error is separated from genuine disagreement. [MX-04]
- **MUST** report cross-language agreement as implementation and numerical evidence only: both versions can share the same mathematical error. [MX-05]
- **SHOULD** compare runtime only at matched accuracy and precision; NI-07 requires disclosing any difference. [MX-06]
- **MUST** compare stochastic implementations statistically; the two languages' random number streams differ, so identical draws are not expected. [MX-07]
