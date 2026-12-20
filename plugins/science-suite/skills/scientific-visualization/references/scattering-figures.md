# Figure conventions for scattering and relaxation data

Plot types and conventions for reduced SAXS/WAXS/GISAXS curves, in situ series, g₂ fits and two-time maps. Data and models: [correlation-experimental-data](../../correlation-experimental-data/SKILL.md); uncertainty: [data-analysis](../../data-analysis/references/uncertainty-and-bayesian-fits.md).

The block below ran with matplotlib (Agg backend, seeded synthetic data) and wrote two PDFs and one PNG to a temporary directory; it renders the three figure types described here.

## Contents
- Conventions
- Which plot for which question
- Code that produces three standard figures
- Journal checklist

## Conventions

- **Axes and units.** q in Å⁻¹ or nm⁻¹ (1 Å⁻¹ = 10 nm⁻¹); state the unit on the axis and never mix units across panels of one figure. Intensity: cm⁻¹ for absolute scale, "a.u." otherwise, and say whether the curve is background-subtracted and normalized.
- **Log axes.** I(q) versus q on log-log axes. Do not plot zero or negative values by clipping them; mask them, or show the noise floor as a line. Show the measured q-range only, with the beamstop and detector-gap regions blank.
- **Error bars.** ±1σ from counting statistics, stated in the caption. Draw them only where they exceed the marker; for dense curves use a thin band. A posterior band states its credible level. Systematic overall-scale uncertainty goes in the caption or a separate bar, not in the per-point error.
- **Masks.** Masked pixels are grey (a colormap's "bad" colour), never zero or black, so they are not read as measured zero intensity.
- **Colormaps.** Perceptually uniform sequential (`viridis`, `magma`) for intensity; a diverging map centred at zero with symmetric limits for differences (for example the difference between two histories); never `jet`. Categorical series: the Okabe-Ito palette (colour-blind safe, used below). Colour by a physical variable (stimulus value, q) with a colourbar, not by an unlabeled index.
- **Colour scale.** Log norm for intensity maps with the lower limit at the noise floor; the same limits across panels that are compared.
- **Series.** For few curves, offset on the log axis by a stated multiplicative factor and say so. For many frames use a heatmap of log I versus (q, t or stimulus) with the stimulus trace in a panel sharing the axis. When the response depends on history, plot against stimulus value with arrows for sweep direction.
- **Fit plots.** Data with error bars, fit as a line, and a residual panel in σ units below with a shared x axis. Draw the baseline (g₂ = 1) as a thin dashed line. Report fit parameters with their uncertainty and the reduced χ² in the caption, not on the figure.
- **Size and fonts.** Design at final size (single column about 3.4 in, double about 7 in), text 6-8 pt at that size, line width at least 0.5 pt. Embed fonts (`pdf.fonttype 42`). Vector (PDF/SVG) for line art; for maps in vector files set `rasterized=True` on the mesh so the file stays small while axes remain vector.
- **Reproducibility.** One script per figure, reading reduced data from a file, with fixed seeds and logged package versions; the caption names the frames and the dose.

## Which plot for which question

| Question | Plot |
|----------|------|
| Overall structure | I(q) log-log with error band, absolute units |
| Guinier regime and R_g | ln I versus q², the fit window marked, residuals below |
| Sharp interface | I q⁴ versus q (plateau) |
| Chain or compact object | Kratky, q²I versus q |
| What changed in the series | heatmap of log I(q,t) with the stimulus panel; difference map I(q,t) − I(q,t_ref) with a diverging map |
| Peak tracking | q*(t) or q*(stimulus), FWHM and area in stacked panels sharing x |
| Dynamics at one q | g₂ versus τ on a log axis, fit and residuals |
| q-dependence | Γ versus q on log-log with slope guides q¹ and q², fit line and band |
| Aging or stimulus response | two-time map C(t₁,t₂) with the diagonal masked, symmetric axes, limits from 1 to 1 + β |
| GISAXS | q_y horizontal, q_z vertical, equal aspect in q, log colour, masks grey, specular and Yoneda positions marked, same colour limits across a series |
| Parameter correlations | pair plot of the posterior (for example `az.plot_pair` in ArviZ 0.x; check the name on 1.x) rather than a table of standard errors |

## Code that produces three standard figures

```python
import os, tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")                                 # headless; remove for interactive use
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
                     "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42})
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]   # colour-blind safe
ANG_INV = r"$q\ (\mathrm{\AA}^{-1})$"
rng = np.random.default_rng(4)

# 1. g2 with fit and residual panel (log tau, residuals in sigma units)
tau = np.geomspace(1e-3, 3.0, 45)
model = lambda t, b, G, a: 1 + b * np.exp(-2 * (G * t) ** a)
sig = 0.004 * np.ones_like(tau)
y = model(tau, 0.25, 6.0, 1.4) + rng.normal(0, sig)
fig, (ax, axr) = plt.subplots(2, 1, figsize=(3.4, 3.4), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})
ax.errorbar(tau, y, sig, fmt="o", ms=3, color=OKABE_ITO[0], label="data, $\\pm1\\sigma$")
tt = np.geomspace(tau[0], tau[-1], 300)
ax.plot(tt, model(tt, 0.25, 6.0, 1.4), color=OKABE_ITO[1], label=r"fit, $\alpha=1.4$")
ax.axhline(1.0, color="0.5", lw=0.6, ls="--")
ax.set_xscale("log"); ax.set_ylabel(r"$g_2(q,\tau)$"); ax.legend(frameon=False)
axr.axhline(0, color="0.5", lw=0.6); axr.plot(tau, (y - model(tau, 0.25, 6.0, 1.4)) / sig, "o", ms=2.5, color=OKABE_ITO[0])
axr.set_ylabel(r"residual ($\sigma$)"); axr.set_xlabel(r"$\tau$ (s)")
out = tempfile.mkdtemp()
fig.savefig(os.path.join(out, "g2.pdf"), bbox_inches="tight"); plt.close(fig)

# 2. in situ series: log-intensity map with the stimulus on a shared time axis, masked pixels shown as bad (grey)
q = np.geomspace(0.01, 0.3, 120); t = np.linspace(0, 200, 100)
strain = 0.5 * (1 - np.cos(2 * np.pi * t / 100))                       # stimulus history
I = 1e3 * (1 + 0.5 * strain[None, :]) / (1 + (q[:, None] * 25) ** 2) + 2.0
I[(q > 0.1) & (q < 0.11), :] = np.nan                                  # detector gap: masked, not zero
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 4.0), sharex=True, gridspec_kw={"height_ratios": [1, 3], "hspace": 0.05})
a1.plot(t, strain, color=OKABE_ITO[1]); a1.set_ylabel("strain")
cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("0.85")
m = a2.pcolormesh(t, q, np.ma.masked_invalid(I), norm=LogNorm(vmin=2, vmax=2e3), cmap=cmap, shading="auto", rasterized=True)
a2.set_yscale("log"); a2.set_xlabel("time (s)"); a2.set_ylabel(ANG_INV)
fig.colorbar(m, ax=[a1, a2], label=r"$I$ (cm$^{-1}$)", pad=0.02)
fig.savefig(os.path.join(out, "series.pdf"), bbox_inches="tight"); plt.close(fig)

# 3. two-time map, diagonal masked, symmetric colour limits tied to the contrast
n = 120; t1, t2 = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
C = 1 + 0.25 * np.exp(-2 * (np.abs(t1 - t2) / (5 + 0.2 * (t1 + t2) / 2)))
C[np.eye(n, dtype=bool)] = np.nan                                      # shot-noise diagonal
fig, ax = plt.subplots(figsize=(3.2, 3.0))
im = ax.imshow(C, origin="lower", cmap="magma", vmin=1.0, vmax=1.25)
ax.set_xlabel(r"$t_1$ (frame)"); ax.set_ylabel(r"$t_2$ (frame)"); fig.colorbar(im, label=r"$C(t_1,t_2)$")
fig.savefig(os.path.join(out, "c2.png"), bbox_inches="tight"); plt.close(fig)
files = sorted(os.listdir(out)); print(files)
assert files == ["c2.png", "g2.pdf", "series.pdf"] and all(os.path.getsize(os.path.join(out, f)) > 3000 for f in files)
```

## Journal checklist

- [ ] Axis labels with units, consistent q unit across panels
- [ ] Error bars or bands defined in the caption
- [ ] Colormap perceptually uniform and colour-blind safe; colourbar labeled
- [ ] Masked regions grey; noise floor or q-range limits shown
- [ ] Residual panel for every fit; reduced χ² in the caption
- [ ] Font size legible at final width; fonts embedded
- [ ] Script, data file and seeds archived
