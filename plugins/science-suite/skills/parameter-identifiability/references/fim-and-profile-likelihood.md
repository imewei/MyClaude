# Sensitivity, Fisher information and profile likelihood

Definitions, assumptions and procedures behind the decision table in [SKILL.md](../SKILL.md). Covariance recipes, Poisson counting statistics and Bayesian fits are in [uncertainty-and-bayesian-fits](../../data-analysis/references/uncertainty-and-bayesian-fits.md); the relaxation fits themselves are in [relaxation-fits](../../jax-optimization-pro/references/relaxation-fits.md). Both only say "use profile likelihood where the covariance fails"; this file gives the procedure and the thresholds.

Every number below comes from `../scripts/stretched_exp_identifiability.py` (numpy + scipy, seeded, about 40 s; its assertions fail if a quoted claim stops holding). Data there: y = A exp[-(t/tau)^beta], A = 1, tau = 1, beta = 0.6, Gaussian noise sd 0.01, 40 log-spaced points, theta = (A, ln tau, beta). "Wide" window: 0.01 to 100 tau. "Short" window: 0.01 to 0.05 tau.

## Contents
- 1. Setting and assumptions
- 2. Structural and practical identifiability
- 3. Sensitivity matrix, Fisher information, spectrum, sloppy models
- 4. Cramer-Rao bound and when it is attained
- 5. Profile likelihood: procedure, thresholds, Wald comparison, shapes
- 6. JAX version (illustrative)

## 1. Setting and assumptions

Data y_i = f(t_i; theta) + e_i, i = 1..n, theta in R^p.

- **Gaussian, known sd.** e_i independent N(0, sigma_i^2), sigma_i known and independent of theta. Residual r_i = (y_i - f(t_i; theta)) / sigma_i, chi2(theta) = sum r_i^2 = -2 ln L + const.
- **Correlated Gaussian noise** (multi-tau lags, pixel splitting, smoothing): chi2 = r^T Sigma^-1 r with the full covariance Sigma; F below becomes S^T Sigma^-1 S. A diagonal-only F is then optimistic.
- **Poisson counts**, y_i ~ Poisson(lambda_i(theta)): -2 ln L = 2 sum (lambda_i - y_i ln lambda_i) + const, and F_jk = sum_i (d lambda_i / d theta_j)(d lambda_i / d theta_k) / lambda_i. Same form as the Gaussian one with the weight 1/lambda_i; it needs the model rate, not the observed count.
- **sd unknown**: see the F-based thresholds in section 5.

All thresholds in section 5 are asymptotic (large n or small noise) and assume the true parameter lies inside the admissible set. Check them by simulation (the script's coverage block) whenever a profile is not close to a parabola.

## 2. Structural and practical identifiability

**Structural (global).** f(.; theta_1) = f(.; theta_2) as functions of t implies theta_1 = theta_2. Local version: true in a neighbourhood. A property of the model and the observable alone, for noise-free data on a rich enough design. Example: y = a b exp(-k t) depends on (a, b) only through c = a b. The sensitivity matrix has rank 2 of 3 for any data: singular values 2.96, 0.147, 1.9e-16 (script, part 0). Remedy: fit c, or fix one of a, b from an independent measurement.

**Local test.** S_ij = d f(t_i) / d theta_j has rank p at generic theta on a rich grid if and only if the sensitivity curves d f / d theta_j (t) are linearly independent functions of t (analytic models). A singular value near machine precision relative to the largest (below about 1e-10 in float64) is an exact degeneracy. There is no sharp threshold between "small" and "zero"; below that, judge by the standard errors and the profile.

**Practical.** With the actual design (times, noise, n) the confidence set for theta_k at the stated level is bounded on both sides inside the admissible range, that is, the profile in section 5 crosses the threshold on both sides before reaching a bound. It depends on the window, the noise and the level, so it must be stated with them.

Structural identifiability is necessary, not sufficient. The stretched exponential is structurally identifiable (smallest singular value of S at the truth above 1e-3), and in the short window its parameters are practically unidentifiable. The reverse cannot happen.

## 3. Sensitivity matrix, Fisher information, spectrum, sloppy models

- Weighted sensitivity (Jacobian) J = W^(1/2) S, W = diag(1/sigma_i^2). F = J^T J = S^T W S, valid when W does not depend on theta (otherwise F has a further term).
- Standard errors and correlations: C = F^-1, sd_j = sqrt(C_jj), rho_jk = C_jk / (sd_j sd_k). Eigen-decomposition F = V diag(lambda_a) V^T. A parameter displacement delta changes chi2 by about delta^T F delta, so one standard error along eigenvector a is lambda_a^(-1/2).
- Condition number kappa(F) = lambda_max / lambda_min = kappa(J)^2 (take the SVD of J rather than eigenvalues of J^T J when kappa is large; in float32 the relative error of the smallest eigenvalue is roughly cond(F) times 1e-7, so use float64).
- **F is not invariant under reparameterisation.** F_phi = D^T F_theta D with D = d theta / d phi. Raw eigenvalues mix units (here A in data units, ln tau and beta dimensionless), so cond(F) depends on the choice. Use log or dimensionless parameters for positive quantities, and also read the unit-diagonal condition number (cond of F scaled to unit diagonal, unchanged by rescaling single parameters, it measures collinearity only) and the correlation matrix.
- F = J^T J is the Gauss-Newton form of the Hessian of chi2 / 2. It drops the term sum_i r_i d^2 f_i / d theta^2 / sigma_i, small at a good fit and near the truth, not when the fit is poor or the model strongly nonlinear.

Results for the one seeded data set per window (script, part 1):

| | wide | short |
|---|---|---|
| eig(F), smallest to largest | 1.9e3, 1.0e4, 1.4e5 | 0.77, 1.1e3, 3.8e5 |
| cond(F) / unit-diagonal cond | 74 / 27 | 4.9e5 / 2.0e4 |
| sd (A, ln tau, beta) | 0.0077, 0.0204, 0.012 | 0.051, 1.10, 0.30 |
| corr(A, ln tau), corr(A, beta), corr(ln tau, beta) | -0.77, -0.86, +0.56 | +0.98, -0.99, -1.00 |
| sd(ln tau) if A is known | 0.0131 | 0.243 |

**Sloppy models.** The eigenvalues of F spread over many decades without a clear gap. Stiff directions (large lambda) are combinations of parameters the data fix well; sloppy directions (small lambda) are combinations they barely constrain. The eigenvectors are mixtures of several parameters, not single ones, so a sloppy model has well-determined collective behaviour and poorly determined individual parameters. Consequences: report the stiff combinations and the predictions (curve bands inside the data window), not each parameter's point value; do not tighten a sloppy direction with a prior unless the prior is a stated physical constraint; do not trust the quadratic form far along a sloppy direction, because the model manifold curves there (use a profile or a refit). Example: three Maxwell modes with adjacent times a factor 2 apart give a log10 spectrum spread of 6.8 decades, a factor 10 apart 3.1 decades (parameters ln g_i, ln tau_i).

What F can and cannot show: a small F^-1 is necessary for practical identifiability, not sufficient (nonlinear effects, bounds). A huge F^-1 or a singular F says that no unbiased estimator determines the parameter.

## 4. Cramer-Rao bound and when it is attained

For an unbiased estimator, Cov(theta_hat) >= F^-1 (matrix inequality; Loewner order). For an estimator with bias b(theta): Cov >= (I + d b / d theta) F^-1 (I + d b / d theta)^T. Bounds, positivity constraints and priors make estimators biased, so the plain bound does not apply to them.

Attained exactly by the least-squares estimator when the model is linear in the parameters with Gaussian noise. For nonlinear models the maximum-likelihood estimator reaches it asymptotically (small noise or many points), under the regularity conditions of section 5.

Run (wide window, 150 simulated data sets per row), sd of the estimate of ln tau against the bound:

| noise sd | bound sd(ln tau) | sd of the MLE | ratio | interquartile-based ratio |
|---|---|---|---|---|
| 0.01 | 0.021 | 0.020 | 0.96 | 0.97 |
| 0.10 | 0.213 | 0.229 | 1.08 | 1.04 |
| 0.40 | 0.852 | 1.829 | 2.15 | 0.96 |

At 1% and 10% noise the bound is attained; at 40% the standard deviation is 2.15 times the bound while the interquartile-based spread stays at 0.96 of it, so the excess comes from outliers in the tail. In the 200-data-set coverage runs the sd of the MLE is 0.99 times the bound in the wide window (interquartile-based 1.06) and 1.01 times in the short window (1.09): the spread is of the order of the bound in both, yet in the short window the Wald interval built from F^-1 covers the true ln tau in 0.865 of the data sets against 0.95 nominal, and the profile interval in 0.955: the sampling distribution is skewed and biased even where its width matches the bound. The bound is a statement about variance, not about the shape of the distribution or about coverage.

## 5. Profile likelihood: procedure, thresholds, Wald comparison, shapes

**Definition.** For psi = g(theta), the profile is chi2_prof(psi) = min over theta with g(theta) = psi of chi2(theta), and Delta(psi) = chi2_prof(psi) - chi2_min >= 0, equal to 0 at the maximum-likelihood estimate.

**Procedure** (`profile_edge` and `interval` in the script):

1. Find the global minimum chi2_min (several starts; keep the lowest). If the reduced chi2 is far from 1, sigma is wrong and every threshold below is wrong.
2. Choose coordinates in which the quantity of interest is one parameter (ln tau, ln of a mean time, ...), so that fixing it is a box constraint.
3. Step outward from the estimate in each direction with geometrically growing steps. At each value fix psi, re-minimise over all other parameters, starting from the previous solution (continuation). Stop when Delta exceeds the threshold or psi reaches a bound.
4. Refine the crossing Delta(psi) = c with a root finder inside the bracket. If a bound is reached with Delta < c, the edge is open (report an infinite edge, not the bound value).
5. Check: Delta >= 0 everywhere (a negative value means chi2_min was not global, restart), Delta rises monotonically away from the estimate (otherwise there are local minima: restart from several points), and record the nuisance parameters at each edge. If one sits on a box bound the edge is set by the bound.
6. Report the interval, the threshold, the window, the noise model and the shape (below).

**Thresholds** (Gaussian, sigma known, Wilks theorem, asymptotic):

| Interval | Condition | 95% value |
|---|---|---|
| pointwise, one parameter | Delta <= chi2_(1; 0.95) | 3.84 |
| simultaneous for all p parameters (projection of the joint region) | Delta <= chi2_(p; 0.95) | p = 2: 5.99, p = 3: 7.81, p = 4: 9.49 |

For m parameters of joint interest (profiled over the rest) use chi2_(m; 0.95). The simultaneous interval is wider by construction: ln tau, short window, pointwise [-1.20, 3.01], simultaneous [-1.51, 3.54]; wide window, pointwise [-0.055, 0.026], simultaneous [-0.073, 0.042].

**sd unknown** (estimated from the residuals, S the residual sum of squares, n points, p parameters; approximate for nonlinear models): pointwise S_prof(psi) <= S_min [1 + F_(1, n-p; 0.95) / (n-p)]; joint region S <= S_min [1 + (p / (n-p)) F_(p, n-p; 0.95)]. This is the same as dividing Delta by s^2 = S_min / (n-p) and comparing with a chi2 quantile, for large n.

**Where Wilks fails.** (a) The parameter of interest lies on a boundary of the admissible set (a non-negative amplitude or variance at 0, beta at an imposed cap; a mode weight at 0 counts only when that mode's time is fixed, because a free time puts the test under (b)): for one parameter on the boundary with the others interior, Delta follows a half-half mixture of a point mass at 0 and chi2_1, so its 95% quantile is the 90% point of chi2_1, 2.71 (Chernoff 1954; Self and Liang 1987); this holds for a test at the boundary value with one parameter on the boundary and the nuisance parameters interior (a simulation of a normal mean with mu >= 0 gives P(Delta = 0) = 0.500 and a 95% quantile of 2.71; script part 9). A confidence interval with an edge pinned to a bound needs its own simulation. (b) A nuisance parameter is unidentified under the null (adding a mode with weight 0 leaves its time free): the likelihood-ratio test for M against M+1 modes does not follow a chi2 law; use held-out prediction or a parametric bootstrap. (c) F singular near the estimate. In every doubtful case run a coverage simulation: simulate from the fit, recompute the interval, count how often it contains the generating value.

**Wald against profile.** Wald: psi_hat +- z sd_psi with sd_psi from F^-1 (delta method for derived quantities, sd_f^2 = grad f^T F^-1 grad f). It equals the interval from replacing the profile by its quadratic approximation at the estimate. It is symmetric, can include impossible values, and is not invariant under reparameterisation (exponentiating a Wald interval for ln tau does not give the Wald interval for tau). The profile interval is invariant under a monotone reparameterisation of psi and can be asymmetric.

Run (script parts 2 and 3). Wide window: profile and Wald agree (ln tau [-0.055, 0.026] against [-0.054, 0.026]; coverage 0.960 against 0.950, 200 data sets). Short window, ln tau: estimate 0.142, profile [-1.20, 3.01] with arms 1.34 below and 2.87 above, Wald [-2.01, 2.29]; coverage 0.955 against 0.865. Nuisance values at the profile edges (A, beta): lower [0.948, 1.198], upper [1.284, 0.153]; the upper edge has beta near its floor of 0.1 but not on it. Short window, beta: lower edge open (the profile stays below 3.84 down to the floor 0.1), upper edge 1.20; Wald [0.004, 1.18] suggests a closed interval that the profile does not support.

**Profile shapes and what to report.**

| Shape | Meaning | Report |
|---|---|---|
| closed, near-parabolic | identified; linear regime | profile or Wald, they agree |
| closed, asymmetric | identified, nonlinear | profile interval, never plus or minus |
| crosses on one side only | identified from one side | a one-sided limit |
| stays below the threshold over the whole admissible range | not identified | say so; fix, reparameterise or add data |
| rises to the threshold only at a box bound or a prior edge | the bound, not the data, closes it | "not determined, limited by the bound"; state the bound |
| flat to numerical precision for every data set | structural degeneracy | reparameterise or fix a parameter |

**Derived quantities** (mean time, local time, a product g tau): reparameterise so that the quantity is a coordinate and profile it (the script's `kind` argument), or constrain g(theta) = psi in the refit. The delta method is the Wald approximation and fails in the same cases.

## 6. JAX version (illustrative, not run)

```python
# illustrative, not run: JAX was not installed when this was written
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)        # float32 loses the smallest eigenvalue once cond(F) nears 1e6

def f(theta, t):                                  # theta = (A, ln_tau, beta), t > 0
    A, ln_tau, beta = theta
    return A * jnp.exp(-jnp.exp(beta * (jnp.log(t) - ln_tau)))

def identifiability(theta_hat, t, sigma):         # sigma: (n,) array
    J = jax.jacfwd(f)(theta_hat, t) / sigma[:, None]          # (n, p) weighted sensitivity
    s = jnp.linalg.svd(J, compute_uv=False)                    # singular values, descending
    F = J.T @ J
    C = jnp.linalg.inv(F)                                      # use pinv if s[-1] / s[0] < 1e-10
    return s[0] ** 2 / s[-1] ** 2, jnp.sqrt(jnp.diag(C)), C / jnp.sqrt(jnp.outer(jnp.diag(C), jnp.diag(C)))
```

`jax.jacfwd` differentiates with respect to the first argument; the forward mode suits few parameters and many points. For an ODE-defined model, differentiate through the solver (Diffrax) or use the forward sensitivity equations; the same J then feeds the same checks.
