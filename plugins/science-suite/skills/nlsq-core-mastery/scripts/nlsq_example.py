#!/usr/bin/env python3
"""
Example: NLSQ non-linear least squares with JAX

Fits a model f(x, *params) with nlsq.fit, which returns (popt, pcov).

Illustrative, not run: nlsq and jax were not installed when this file was edited.
The call follows the signature of nlsq.fit in the NLSQ v0.8.2 source
(nlsq/__init__.py: fit(f, xdata, ydata, p0, sigma, absolute_sigma, check_finite,
bounds, method, workflow, ...)).
"""

import jax
import jax.numpy as jnp
import numpy as np
from nlsq import fit


def decay_model(x, A, lambda_, C):
    """Simple exponential decay model: A * exp(-lambda * x) + C"""
    return A * jnp.exp(-lambda_ * x) + C


def main():
    print("Running NLSQ example...")

    # 1. Generate synthetic data
    key = jax.random.PRNGKey(0)
    x = jnp.linspace(0, 10, 100)
    true_params = (5.0, 0.5, 1.0)  # A, lambda, C
    y_clean = decay_model(x, *true_params)
    y_noisy = y_clean + 0.1 * jax.random.normal(key, x.shape)

    # 2. Define initial guess and bounds
    p0 = [1.0, 0.1, 0.0]
    # Bounds: A > 0, lambda > 0, C unrestricted
    bounds = ([0.0, 0.0, -np.inf], [np.inf, np.inf, np.inf])

    # 3. Fit the model using NLSQ
    # workflow="auto" selects appropriate solver based on problem size
    popt, pcov = fit(decay_model, x, y_noisy, p0=p0, bounds=bounds, workflow="auto")

    # 4. Report results: the model has the form f(x, *params), so popt is ordered (A, lambda, C)
    perr = np.sqrt(np.diag(pcov))
    print("\nFit Results:")
    for name, truth, value, err in zip(("A", "lambda", "C"), true_params, popt, perr):
        print(f"{name:7s} true {truth:6.3f}  fitted {float(value):7.4f} +- {float(err):.4f}")


if __name__ == "__main__":
    main()
