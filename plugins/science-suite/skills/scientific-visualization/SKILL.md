---
name: scientific-visualization
disable-model-invocation: true
description: Create publication-quality scientific visualizations across physics, biology, chemistry, and climate science, in Python and Julia, with uncertainty quantification, multi-dimensional data, domain-specific plots, and scattering and relaxation figures (I(q) with Poisson error bands, in situ I(q,t) maps with a stimulus trace, g₂ fits with residual panels, two-time maps, GISAXS panels). Use when making journal figures (Nature/Science), plotting error bars and confidence intervals, choosing a plot type for domain data, or setting matplotlib or Makie DPI, fonts and palettes for papers.
---

# Scientific Visualization

Expert guide for creating research-grade figures that meet international publication standards (Nature, Science, etc.).

## Expert Agent

For creating publication-quality figures, complex multi-dimensional plots, and interactive visualizations, delegate to the expert agent:

- **`research-expert`** (research-suite): Unified specialist for Scientific Visualization and Communication.
  - *Plugin*: `research-suite` (dispatch as `research-suite:research-expert`)
  - *Capabilities*: Matplotlib/Makie styling, domain-specific plotting, and adherence to publication standards.

## 1. Uncertainty & Statistical Visualization

Always include uncertainty quantification to ensure scientific integrity.

### Python (Matplotlib/Seaborn)
```python
import matplotlib.pyplot as plt
import numpy as np

# y_std is the spread of the data (variability), not the uncertainty of the mean.
# For a confidence interval of the mean use sem = y_std / np.sqrt(n), n = independent replicates (correlated samples need a correlation-aware SEM), with a t (or z) multiplier,
# e.g. yerr = scipy.stats.t.ppf(0.975, n - 1) * sem, and state which one the caption shows.
plt.errorbar(x, y_mean, yerr=y_std, fmt='o-', capsize=3)
plt.fill_between(x, y_mean - y_std, y_mean + y_std, alpha=0.3, label='±1σ (variability)')
```

### Julia (Plots.jl/Makie.jl)
```julia
using Plots
plot(x, y, ribbon=y_std, fillalpha=0.3, label="Data ± σ (variability)")
```

## 2. Domain-Specific Visualizations

### Physics & Engineering (Vector Fields)
- **Python**: Use `plt.streamplot` for streamlines and `plt.quiver` for vector fields.
- **Julia**: Use `Makie.streamplot` or `Plots.quiver`.
- **Phase diagrams**: Plot the order parameter or phase label over the control-parameter grid with `plt.pcolormesh`/`plt.contourf` (Julia: `heatmap`/`contourf`) and draw phase boundaries with `plt.contour`; no worked example here.

### Molecular Biology & Chemistry
- **Structures**: Use `biopython` or `ASE` in Python (`ase.visualize.plot.plot_atoms` renders to Matplotlib); `BioStructures.jl` in Julia. For ray-traced or interactive molecular renderings use an external viewer (e.g. PyMOL, VMD, OVITO).
- **Networks**: Use `networkx` (Python) or `Graphs.jl` (Julia).

### Climate & Geospatial
- **Python**: Use `Cartopy` for map projections and `GeoPandas`.
- **Julia**: Use `GeoMakie.jl`.

## 3. Publication Standards Checklist

- [ ] **DPI**: 300 DPI for print (PDF/EPS), 600 DPI for high-res raster (PNG).
- [ ] **Fonts**: Use standard serif (Times New Roman) or sans-serif (Arial/Helvetica) as required by the journal.
- [ ] **Colorblind Safety**: Use perceptually uniform colormaps like `viridis`, `magma`, or IBM design palettes. Avoid "rainbow" or "jet".
- [ ] **Sizing**: Match figure width to journal column specs (typically 3.5" for single, 7" for double).
- [ ] **Units**: Ensure all axes have clear labels with SI units in parentheses.

## 4. High-Performance Rendering

For large datasets (>10^6 points):
- **Python**: Use `Datashader` or `VisPy` for GPU-accelerated rendering.
- **Julia**: Use `Makie.jl` for native GL-based interactive visualization.

## 5. Scattering and Relaxation Figures

- I(q) on log-log axes with the unit on the axis (Å⁻¹ or nm⁻¹, never mixed); mask non-positive values and detector gaps (grey "bad" colour), do not clip them to zero.
- Error bars are ±1σ from counting statistics, stated in the caption; overall-scale (transmission, thickness) uncertainty goes in the caption.
- Series: heatmap of log I(q,t) with the stimulus trace in a panel sharing the axis, or I versus stimulus value with sweep arrows when the response is history-dependent.
- Fits: data with error bars, fit line, residual panel in σ units, baseline g₂ = 1 as a thin line; Γ versus q on log-log with slope guides.
- Two-time maps: diagonal masked, limits from 1 to 1 + β. Intensity maps: perceptually uniform colormap, log norm from the noise floor, same limits across compared panels.
- Colour-blind-safe palette (Okabe-Ito) for categorical series; rasterize meshes in vector files.

## Further reading in this skill

- `references/scattering-figures.md`: runnable code for a g₂ fit with residuals, a series map with a stimulus panel and a two-time map, plus a plot-type table and a journal checklist.
