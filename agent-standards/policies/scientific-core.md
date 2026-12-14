## Scientific engineering core

- **MUST** read the repository instructions, dependency manifests, existing tests, and relevant implementation before editing. **SHOULD** follow established conventions unless a change is explicitly requested. [SC-01]
- **MUST**, for nontrivial numerical changes, state the mathematical problem, assumptions, shapes, invariants, expected accuracy, and acceptance criteria, and check the assumptions a candidate algorithm requires (smoothness, stiffness, convexity, conditioning, problem size) before selecting it. [SC-02]
- **MUST** make precision, tolerances, units, and scaling or nondimensionalization conventions explicit. [SC-03]
- **SHOULD** keep the model, numerical method, experiment configuration, and presentation separate. [SC-04]
- **SHOULD** prefer established libraries and the smallest correct change. **MUST** verify APIs against the installed version. **MUST NOT** invent functions or silently add dependencies. [SC-05]
- **SHOULD** use stable formulations, appropriate scaling, linear solves rather than explicit inverses, and structure-aware algorithms. **MUST** check conditioning, domain constraints, and nonfinite values wherever they can arise. [SC-06]
- **MUST** document nondifferentiable operations, discontinuities, and gradient limitations in code that is differentiated. [SC-07]
- **MUST**, before interpreting fitted parameters, assess both structural identifiability (whether ideal, noise-free data could determine them, for example by symbolic or sensitivity-rank analysis) and practical identifiability (whether the actual data can, for example by profile likelihoods, Fisher-information conditioning, or posterior correlations), and report non-identifiable combinations. [SC-08]
- **MUST**, for consequential computational results, record seeds, dependency versions, data provenance, algorithm settings, precision, hardware, and the commands that produced them. Routine non-numerical changes need no provenance record. [SC-09]
- **SHOULD** profile before optimizing. **MUST** separate setup and compilation from steady-state timing, repeat measurements, and report actual measurements rather than inferred speedups. [SC-10]
- **MUST** keep changes scoped. **MUST NOT** rewrite unrelated code or weaken tests. [SC-11]
- **MUST** check array shapes where broadcasting could silently produce a wrong result (for example, combining shapes `(n,)` and `(n, 1)` yields `(n, n)`), by asserting expected shapes at function boundaries. [SC-12]
