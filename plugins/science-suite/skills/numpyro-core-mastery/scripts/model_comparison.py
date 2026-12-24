#!/usr/bin/env python3
"""Model comparison using PSIS-LOO (ArviZ >= 1.0, which no longer provides WAIC)."""

import arviz as az
import numpyro
from numpyro.infer import log_likelihood

numpyro.enable_x64()  # float64; the default is float32


def compare_models(models_dict, data_x, data_y):
    """
    Rank models by expected log pointwise predictive density (higher is better).

    Args:
        models_dict: {name: (model_fn, posterior_samples)}, each model called as model(x, y)
        data_x: Input data
        data_y: Output data

    Returns:
        pandas.DataFrame: the ArviZ comparison table, best model first.
        Check for Pareto-k warnings before trusting the ranking.
    """
    traces = {}
    for name, (model, samples) in models_dict.items():
        log_lik = log_likelihood(model, samples, data_x, data_y)
        traces[name] = az.from_dict(
            {
                # flat samples are treated as one chain
                "posterior": {k: v[None] for k, v in samples.items()},
                "log_likelihood": {k: v[None] for k, v in log_lik.items()},
            }
        )

    table = az.compare(traces, round_to="none")  # the default rounds the returned values
    print(table)
    return table
