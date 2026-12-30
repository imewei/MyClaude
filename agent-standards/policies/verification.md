## Verification

Three levels, each answering a different question. Passing one does not establish the next.

1. Implementation verification: is the specified model implemented correctly? Unit tests, reference implementations, review.
2. Numerical verification: is the mathematical problem solved accurately enough? Convergence studies, residuals, precision and tolerance refinement.
3. Scientific validation: does the model represent the phenomenon? Experimental data, predictive checks.

- **MUST** state which verification level each claim rests on. **MUST NOT** report solver convergence or passing tests as evidence of scientific validity. [VF-01]
- **MUST NOT** use the implementation under test, or an earlier version of it, as its sole reference solution. [VF-02]
- **SHOULD** check optimized implementations against a simpler reference implementation. [VF-03]
- **MUST** test the nominal, boundary, extreme, and failure cases that apply, including accepted degenerate inputs (zero, empty, singular, coincident) and rejection outside the supported domain. **SHOULD** use a few independent checks that a wrong implementation would fail. **SHOULD NOT** add near-duplicate tests, mocks of numerical code, or tests of private details. [VF-04]
- **MUST** distinguish absolute, relative, discretization, solver, floating-point, and statistical errors. **MUST** derive test tolerances from scale and error budgets, not arbitrary constants. [VF-05]
- **MUST** verify gradients independently when derivatives matter, against analytical derivatives, an independent implementation, or directional finite differences whose step and precision suit the conditioning. [VF-06]
- **SHOULD** test stochastic claims statistically rather than by identical random draws across platforms. [VF-07]
- **MUST** show that consequential numerical conclusions are stable under refinement of step size, mesh, tolerance, or precision. [VF-08]
- **MUST** judge solution quality by residuals or invariants appropriate to the problem, not by solver success status alone. [VF-10]
- **MUST**, before declaring completion, report changed files, mathematical implications, tests executed and their outcomes, the verification levels reached, remaining uncertainty, and untested platforms or configurations. Device-specific numerical or performance claims require runs on that device. **MUST** mark checks that do not apply as not applicable, with a reason, rather than as done. [VF-09]
