# NumPyro Examples

Worked models adapted from the [NumPyro project](https://github.com/pyro-ppl/numpyro) (Apache-2.0; each file keeps its notice). Several
download a data set on first run, and some need extra packages (Flax, TensorFlow Probability, JAXNS, matplotlib); read the imports first.

Slow or special cases at the default settings on a CPU: `hmcecs.py` (try `--dataset mock --subsample_size 5 --num_blocks 5`) and
`hmm_enum.py` (try `-n 100 --num-warmup 100 --num-sequences 6 -d 8`) take over 25 minutes. `hsgp.py --num-chains 4` takes 7
to 20 minutes and converges (R-hat 1.01, no divergences on 2026-12-30). `gaussian_shells.py` needs `jaxns<3` (NumPyro 0.23 does not support
3.0; tested with 2.6.9 on current JAX), and `funsor` for `--enum`.

## basic

| File | Model |
|---|---|
| `basic/annotation.py` | Bayesian Models of Annotation |
| `basic/horseshoe_regression.py` | Horseshoe Regression |
| `basic/sparse_regression.py` | Sparse Regression |

## hierarchical

| File | Model |
|---|---|
| `hierarchical/baseball.py` | Baseball Batting Average |
| `hierarchical/capture_recapture.py` | CJS Capture-Recapture Model for Ecological Data |
| `hierarchical/funnel.py` | Neal's Funnel |
| `hierarchical/mortality.py` | Modelling mortality over space and time |
| `hierarchical/stochastic_volatility.py` | Stochastic Volatility |
| `hierarchical/ucbadmit.py` | Generalized Linear Mixed Models |

## time_series

| File | Model |
|---|---|
| `time_series/ar2.py` | AR2 process |
| `time_series/hmm.py` | Hidden Markov Model |
| `time_series/hmm_enum.py` | Enumerate Hidden Markov Model |
| `time_series/holt_winters.py` | Holt-Winters Exponential Smoothing |
| `time_series/ode.py` | Predator-Prey Model |

## advanced

| File | Model |
|---|---|
| `advanced/bnn.py` | Bayesian Neural Network |
| `advanced/dais_demo.py` | AutoDAIS |
| `advanced/gaussian_shells.py` | Nested Sampling for Gaussian Shells |
| `advanced/gp.py` | Gaussian Process |
| `advanced/hmcecs.py` | Hamiltonian Monte Carlo with Energy Conserving Subsampling |
| `advanced/hsgp.py` | Hilbert space approximation for Gaussian processes |
| `advanced/neutra.py` | Neural Transport |
| `advanced/prodlda.py` | ProdLDA with Flax |
| `advanced/vae.py` | Variational Autoencoder |
