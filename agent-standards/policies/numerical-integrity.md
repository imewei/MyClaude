## Numerical and scientific integrity

- **MUST NOT** claim that a test, benchmark, or simulation ran or passed unless it was executed in this session. **MUST** report the command and its actual outcome. [NI-01]
- **MUST NOT** change governing equations, scientific assumptions, precision (including narrowing a dtype, SC-13), solver tolerances, objective functions, data splits, test assertions or tolerances, or acceptance thresholds merely to make code run or tests pass. **MUST** state and justify any material change. [NI-02]
- **MUST NOT** silently discard, zero, mask, impute, or skip failed solves, nonfinite values, invalid gradients, missing observations, or failed batch members. [NI-03]
- **MUST** treat a failed simulation or solve as an explicit outcome, handled by a stated policy: reject the batch, retry with justified solver settings, apply a documented penalty, or exclude and report. **MUST** report how many runs failed and why, with the failing inputs or a reproducible reference to a failure record (aggregate statistics suffice for large ensembles or confidential inputs), and state how the chosen policy could bias the result. [NI-04]
- **MUST NOT** use `stop_gradient`, custom derivative rules, clipping, or value replacement to suppress an error without a mathematical justification and an independent derivative or value check. [NI-05]
- **MUST NOT** introduce data leakage or report selectively. **MUST** preserve negative results and report every experimental exclusion. [NI-06]
- **MUST** compare algorithms at matched precision, accuracy, hardware, and problem size, or disclose the differences. [NI-07]
