# Identifiability of relaxation, creep, aging and correlation fits

What the data window, the noise and the model form decide for a stretched exponential and for sums of modes. The generic tools (F, profile likelihood, thresholds) are in [fim-and-profile-likelihood](fim-and-profile-likelihood.md). Fits and error bars: [relaxation-fits](../../jax-optimization-pro/references/relaxation-fits.md). Priors, label switching and permutation-invariant summaries for mode sums: [relaxation-kinetics-inference](../../bayesian-inference/references/relaxation-kinetics-inference.md), sections 2 and 3.

Numbers come from `../scripts/stretched_exp_identifiability.py` (same setup as the other reference: A = 1, tau = 1, beta = 0.6, noise sd 0.01, 40 log-spaced points, theta = (A, ln tau, beta)). Windows in units of tau: wide 0.01 to 100, short 0.01 to 0.05, late 1 to 10.

## Contents
- 1. The stretched exponential: where the information is and the ridge
- 2. The experimental window
- 3. Reparameterisation
- 4. Sums of exponentials (multi-mode Maxwell spectra)
- 5. Creep, aging and correlation-function fits
- 6. Experiment design: where to add points

## 1. The stretched exponential: where the information is and the ridge

y = A exp(-u), u = (t/tau)^beta. Sensitivities: d y / d A = e^-u; d y / d ln tau = A beta u e^-u; d y / d beta = -A u ln(t/tau) e^-u.

- u e^-u is largest at u = 1, that is t = tau for any beta. Sensitivity to ln tau falls off for t well below tau (like u) and well above tau (like e^-u). A window that ends well before tau has little information on tau.
- For t much smaller than tau, y is close to A - B t^beta with B = A tau^-beta. The data then fix A, B and beta through a short stretch of a power law; A and beta become nearly collinear and ln tau = (ln A - ln B) / beta inherits their errors amplified by 1/beta. This is the ridge: short window, corr(A, beta) = -0.99, corr(ln tau, beta) = -1.00, cond(F) = 4.9e5 (against 74 in the wide window), sd(ln tau) = 1.10 against 0.020.
- The sign of corr(ln tau, beta) depends on the window and on whether A is free: +0.56 in the wide window with A free, -1.00 in the short one. The sibling reference reports -0.18 for tau inside the window with A fixed (a grid posterior). These are different regimes, not a contradiction.
- Fixing A from an independent measurement helps a lot where the ridge is strong: sd(ln tau) 1.10 to 0.243 in the short window, 0.0204 to 0.0131 in the wide one (Fisher values, one data set each).
- Profile intervals (95% pointwise), one seeded data set: wide, ln tau [-0.055, 0.026], beta [0.594, 0.642]; short, ln tau [-1.20, 3.01], beta with an open lower edge (down to the floor 0.1) and upper edge 1.20. Treat the short-window point estimates (here beta_hat = 0.59, tau_hat = 1.15) as one draw from a skewed distribution.

## 2. The experimental window

Fisher sd at the true values, t_min = 0.01 tau, 40 points on a log grid ending at t_max (script, part 5):

| t_max / tau | sd(ln tau) | sd(beta) | cond(F) |
|---|---|---|---|
| 0.05 | 0.960 | 0.281 | 3.8e5 |
| 0.1 | 0.311 | 0.115 | 4.0e4 |
| 0.3 | 0.066 | 0.041 | 2.0e3 |
| 1 | 0.018 | 0.018 | 117 |
| 3 | 0.017 | 0.012 | 86 |
| 10 | 0.019 | 0.010 | 81 |
| 100 | 0.021 | 0.012 | 80 |

- **Time span against tau.** sd(ln tau) falls by a factor of about 50 between t_max = 0.05 tau and t_max = tau, then stays flat: the window has to reach about one tau (with A free). Beyond that, extra decades improve beta and little else. In a real measurement tau is not known in advance, so a window that ends before the decay is half done is a warning in itself.
- **Noise.** F scales as 1/sigma^2, so every sd scales linearly with the noise sd at fixed design. Halving the noise is worth as much as quadrupling the points.
- **Sampling density.** At fixed window, sd falls as 1/sqrt(n) (ratio of sd for n = 20, 40, 80 within 0.15 of sqrt 2, asserted). The 40 points here are 57 per decade in the short window and 10 per decade in the wide one, so denser sampling inside a short window does not rescue it.
- **Number of decades.** For one mode here, two decades ending at tau already give sd(ln tau) = 0.018, and reaching 10 tau nearly halves sd(beta) (0.018 to 0.010). For M modes the number of separable modes is limited by the decades available and by the noise (section 4).
- Lower window edge: a missing early part (instrument dead time) removes the information on A and moves the data to t above tau, which changes which time is best determined (section 3).

## 3. Reparameterisation

A reparameterisation changes the shape of the ridge, not the information. Use it so that the reported parameter is the one the data constrain, and so that the fit and the intervals behave.

- **ln tau (and ln of any positive rate, modulus, amplitude).** Removes the positivity bound, equalises scales across samples and q, makes errors symmetric on a relative scale. The profile interval maps exactly through exp; a Wald interval does not.
- **Mean relaxation time** <tau> = tau Gamma(1 + 1/beta) = (tau/beta) Gamma(1/beta), so ln<tau> = ln tau + g(beta), g(beta) = ln Gamma(1 + 1/beta), with g' = -psi(1 + 1/beta) / beta^2 < 0 for 0 < beta below about 2 (psi the digamma function). By the delta method ln<tau> has the smaller variance than ln tau if and only if 2 rho sd(ln tau) > |g'| sd(beta), with rho = corr(ln tau, beta). So a positive rho is necessary, not sufficient (wide window: rho = +0.56, no gain). rho is strongly negative when the window ends before tau (short window: -1.00), and then the mean time is worse.
- **Local time at the window centre** T_c = 1 / r(t_c), r = -d ln y / dt = (beta / t) (t/tau)^beta, so ln T_c = ln t_c - ln beta - beta (ln t_c - ln tau). It does not involve A and describes the curve where the data are (with A fixed it is not always the narrowest, see the table below); T_c = tau for beta = 1. Use it as a well-determined coordinate for comparing samples measured on the same window, and convert to tau with a stated tail model. (The name is this skill's, not a standard one.)
- **Centred predictors.** For ln tau = ln tau_ref + mu ln(t_w / t_ref) (aging) or ln Gamma against ln q, centre the regressor at its weighted mean (t_ref, q_ref; weights 1/sd^2 of the per-window ln tau): intercept and slope then decorrelate exactly in the weighted straight-line fit.
- **Modulus-time products.** For one Maxwell mode (g, tau): in the terminal regime omega tau << 1, G'' = g tau omega (1 + O((omega tau)^2)), so loss-modulus data alone fix the product eta = g tau (that mode's contribution to the zero-shear viscosity), not g and tau separately; G' adds g tau^2 omega^2. On the glassy side omega tau >> 1, G' tends to g and G'' to g / (omega tau), so the data fix g and g/tau. In time, for t << tau, G(t) = g (1 - t/tau + ...) fixes g and g/tau.

Widths of the 95% pointwise profile interval of ln(time), median over 30 data sets per window, A free (script, part 4):

| window | ln tau | ln mean time | ln T_c |
|---|---|---|---|
| short (0.01 to 0.05 tau) | 3.70 | open (infinite) | 0.26 |
| wide (0.01 to 100 tau) | 0.083 | 0.086 | 0.063 |
| late (1 to 10 tau) | 1.17 | 0.57 | 0.11 |

The mean time is narrower than tau in 0% (short), 10% (wide) and 100% (late) of the 30 data sets. The same comparison from Fisher information at the true values (delta method), sd of ln(time):

| window | A free: tau / mean / T_c | A fixed: tau / mean / T_c |
|---|---|---|
| short (0.01 to 0.05 tau) | 0.960 / 1.569 / 0.065 | 0.220 / 0.299 / 0.055 |
| 0.01 to 1 tau | 0.018 / 0.046 / 0.015 | 0.018 / 0.031 / 0.008 |
| wide (0.01 to 100 tau) | 0.021 / 0.022 / 0.016 | 0.013 / 0.021 / 0.014 |
| late (1 to 10 tau) | 0.283 / 0.141 / 0.028 | 0.017 / 0.014 / 0.024 |

Reading: the mean time is not generally the better-determined time. With the amplitude free it is better by about a factor of two only when the window starts at or after tau (the early decay is missing), equal to tau in a wide window, and worse or open when the window ends at or before tau (2.5 times worse for 0.01 to 1 tau). With the amplitude fixed it is never clearly better (at best 0.014 against 0.017 in the late window). T_c is the best of the three in every window with A free, but not in the late window with A fixed (0.024 against 0.014 and 0.017). One short-window fit gives ln<tau> in [-1.26, open]; the upper edge sits at beta = 0.13 near the floor 0.1, so it is a limit set by the allowed range, not a measurement. The two sibling references weigh the times differently (one prefers the mean time for comparing samples, one the 1/e time); the run says the choice depends on the window, so state the window with whichever time is reported.

## 4. Sums of exponentials (multi-mode Maxwell spectra)

G(t) = sum_i g_i exp(-t/tau_i). Recovering the modes from a noisy G(t) is an inverse Laplace transform, which is ill-posed: the singular values of the transform decay exponentially, so noise is amplified without limit as the number of modes grows. Several parameter sets, and different numbers of modes, fit the same noisy curve within its noise (established). What the data fix are smooth functionals: G(t) itself inside the window, and, when the window reaches the short and long ends, the plateau sum g_i and the area eta_0 = sum g_i tau_i; not the individual (g_i, tau_i).

Run (script, part 6): three modes, g = (0.3, 0.4, 0.3), times (1/r, 1, r) with r the adjacent-time ratio, 40 log-spaced points on 0.01 to 100, noise sd 0.01, parameters (ln g_i, ln tau_i). Expected (noise-free) profile: move the middle ln tau by -0.3 and +0.3 (-26% and +35% in tau), refit the other five parameters from five starts.

| adjacent ratio r | log10 spread of eig(F) | profile chi2 for ln tau of the middle mode moved by -0.3 / +0.3 |
|---|---|---|
| 10 | 3.1 decades | 7.4 / 7.0 (excluded at 95%, threshold 3.84) |
| 2 | 6.8 decades | 0.01 / 0.01 (not detectable) |

So with adjacent times a factor 2 apart the middle time is not determined at 1% noise on this window, while a factor 10 is. This is one configuration, not a law; the check generalises: perturb one tau_i in your own fit, refit the rest, and read the profile chi2. Heuristic from these two cases: adjacent times need a ratio well above 2 (10 worked) at 1% noise, and more at higher noise.

- A free fit of M modes then reports the exchange of weight between neighbours, not their times. Report permutation-invariant summaries (the curve G(t) with its band, the total strength, the strength-weighted mean of ln tau and its width), as the sibling reference recommends.
- Choosing M: the likelihood-ratio test of M against M + 1 modes is invalid (the new mode's time is unidentified when its weight is 0, and the weight sits on a boundary). Use held-out curves or protocols, or a parametric bootstrap.
- A mode with tau far above t_max looks like a constant plus a ramp and trades off against the baseline and, in creep, against the flow term (below).

## 5. Creep, aging and correlation-function fits

- **Creep.** J(t) = J_0 + sum_i J_i (1 - exp(-t/tau_i)) + t/eta. A retardation mode with tau_i much larger than t_max gives J_i t / tau_i, which is indistinguishable from the flow term t/eta: only J_i / tau_i + 1/eta is determined. A window that does not reach the terminal slope cannot report eta; report a lower bound (profile open on one side).
- **Aging.** tau(t_w) = tau_0 t_w^mu: centre ln t_w (section 3). Each age window has its own tau, beta ridge; the window-per-age fit propagates that uncertainty into mu through the weights. Two ages are not a scaling test; three or more spanning a decade or more is a reasonable minimum `[heuristic]`.
- **g2(q, t) - 1 = c exp[-2 (Gamma t)^alpha]** (Siegert form). c plays the role of A; the same ridge appears between c, Gamma and alpha, and a short lag window against 1/Gamma has the same cure: extend the lags, or fix c from the short-lag plateau or a static reference. The sibling run reports corr(ln Gamma, alpha) = +0.86 for lags reaching about 2/Gamma.

## 6. Experiment design: where to add points

For a new point at time t with sensitivity row s(t) = (d y / d theta)(t) / sigma, F_new = F + s s^T, and by the Sherman-Morrison formula the variance of a scalar parameter (gradient vector e) falls from e^T F^-1 e to e^T F^-1 e - (e^T F^-1 s)^2 / (1 + s^T F^-1 s). Choose the candidate time that maximises the reduction (c-optimal design for that parameter); to shrink the whole ellipsoid maximise s^T F^-1 s (D-optimal, from det(F + s s^T) = det F (1 + s^T F^-1 s)).

Run (script, part 8): short-window fit, candidates 1e-3 to 1e3 tau. The best added point is at 1.3 tau, beyond the window end (0.05). The linearised sd(ln tau) predicts 1.10 to 0.046; the actual check (add the point with noise, refit, recompute the profile) gives a 95% profile width of ln tau of 4.21 before and 0.17 after.

Cautions: the design is local, computed at a parameter estimate that is itself poorly determined here, so add points sequentially (a few at a time, refit, repeat) and spread them over a decade rather than trusting one optimum. The aim is to reach the region where the sensitivity of the poorly determined parameter is largest (about t = tau for ln tau), and to put the extra points where the profile is steepest to learn, not on the side already closed. For hypothesis tests and between-specimen planning, the research-suite experiment-designer skill has a precision-planning reference (`references/precision-planning.md` in that plugin) that simulates and refits interval widths for a stretched exponential with amplitude and baseline free; it uses a different grid and noise, so its numbers are not interchangeable with those above.
