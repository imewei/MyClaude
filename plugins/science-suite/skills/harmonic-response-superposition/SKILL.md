---
name: harmonic-response-superposition
disable-model-invocation: true
description: Harmonic response analysis and time-temperature superposition (TTS) — complex modulus, WLF and Arrhenius shift factors, vertical shifts, master curves, and where TTS fails (thermorheological complexity, van Gurp-Palmen test, bond exchange vs segmental activation energies, Boltzmann superposition needing linearity and no aging). Use when building a master curve, testing whether shifting is valid for an associative network, vitrimer or filled polymer, or reporting shift-factor uncertainty. Spectrum fitting goes to constitutive-equations; bond kinetics to transient-networks-and-can.
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `../<name>/SKILL.md`, relative to this file's folder (this file was itself loaded by Read, so `${CLAUDE_PLUGIN_ROOT}` is not substituted here). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

# Harmonic Response & Time-Temperature Superposition

Building master curves and analyzing harmonic loading response.

## Expert Agent

- **`continuum-mechanics-engineer`** — TTS master-curve construction and harmonic response analysis.

## Harmonic Response

Steady-state response to sinusoidal loading is characterized by the complex modulus `E*(ω) = E'(ω) + iE''(ω)` (see `science-suite:dma-rheology` for the physical meaning of E'/E''). The phase lag between stress and strain is `δ = arctan(E''/E')`.

## Time-Temperature Superposition (TTS)

Many polymers are thermorheologically simple: their relaxation spectrum shifts uniformly with temperature without changing shape. This lets frequency sweeps measured at several temperatures be shifted horizontally along the frequency axis and stitched into one "master curve" spanning far more decades of effective frequency than any single measurement could reach directly.

### WLF Equation

```text
log10(a_T) = -C1 (T - T_ref) / (C2 + T - T_ref)
```

- `a_T`: horizontal shift factor for temperature T relative to reference temperature `T_ref` (relaxation times scale as `τ(T) = a_T τ(T_ref)`).
- `C1`, `C2`: material-specific constants (WLF's universal-average values, C1≈17.44, C2≈51.6 K, hold only for T_ref = T_g, and C1≈8.86, C2≈101.6 K for T_ref = T_g + 50 K; use them as a starting guess only and always fit to the material's own data).
- Shift each isothermal curve along the log-frequency axis by `log(a_T)` (equivalently, plot against reduced frequency `ω·a_T`; `a_T < 1` for `T > T_ref` moves the curve to lower frequency); overlapping segments should collapse onto a single smooth curve if the material is thermorheologically simple.

### Arrhenius and Vertical Shifts

- Arrhenius: `ln a_T = (E_a/R)(1/T − 1/T_ref)`, for thermally activated processes (bond exchange, sticker dissociation) and for T well above Tg.
- Apparent activation energy of WLF: `E_app(T) = R ln10 · C1 C2 T² / (C2 + T − T_ref)²`. It rises steeply on cooling toward `T_ref − C2`; a single `E_a` quoted from a WLF region is not a bond energy.
- Vertical shift: for rubber-like entropic elasticity `b_T = ρT/(ρ_ref T_ref)`, applied as `G_red = G/b_T`. A vertical shift beyond this is a signal that the network itself changes with T (see below), not a fitting convenience.

## Limits of TTS

TTS requires every relaxation process inside the measured window to share one shift factor `a_T` (a melt with separate Rouse and terminal modes still superposes if both shift alike). It is a hypothesis to test, not a procedure that returns a valid answer whenever curves can be pushed together. Tests, in order of cheapness:

| Test | Valid if | Fails when |
|------|----------|------------|
| One `a_T` superposes G' and G'' together | Both collapse with the same shift (and `b_T`) | G' and G'' need different shifts |
| van Gurp–Palmen: phase angle δ against \|G*\| (divide by `b_T` if used), no horizontal shift | Curves from all T fall on one line | Curves fan out: shape changes with T |
| `a_T(T)` smooth, one functional form | One WLF or one Arrhenius branch | A kink, a change of curvature, or a WLF-to-Arrhenius crossover |
| Relaxation-test shifts equal oscillation shifts | Same `a_T` | Different: nonlinearity or complexity |
| Reproducibility: first temperature repeated at the end | G' returns | G' drifts: aging or chemistry |

**Associative and exchangeable networks fail TTS in predictable ways.** Segmental (WLF) and bond-exchange or sticker-dissociation (Arrhenius) processes have different activation energies, so their separation changes with T. The glassy/Rouse side of the spectrum and the exchange-limited terminal side then do not shift together; in a synthetic example (WLF fast process, 90 kJ/mol exchange process) the slow loss peak lands about 7 decades apart in reduced frequency between 350 K and 400 K after registering the fast process (`references/tts-limits-and-shift-factors.md`). Other causes: closed-bond fraction depends on T (plateau modulus not ∝ T), filler-network or bound-layer relaxation with its own T dependence, crystallization or phase separation, side reactions during the test. Heuristic: the apparent activation energy of a sticky terminal time often contains a segmental-friction contribution, so it is not the bond energy alone.

When the tests fail: shift only inside windows where one process dominates and report one `a_T(T)` per process; or fit all temperatures at once with a model giving each process its own T dependence (preferred, it makes the failure a result); never quote a single master curve as if it were valid.

**Boltzmann superposition** (`σ(t) = ∫ G(t−s) γ̇(s) ds`, which TTS builds on) needs two things: linearity (stress proportional to strain: check the amplitude) and time-translation invariance (G depends on `t − s` only). Aging, thixotropic or damaged samples violate the second: the response depends on waiting time, `G(t, t_w)`, and the integral and any master curve are not defined. Repeat a point; drift of G' at fixed T is the test.

## Workflow

1. Collect frequency sweeps at multiple temperatures (from `science-suite:dma-rheology`), each inside the LVE limit at that temperature (the limit moves with T) and after the same thermal conditioning.
2. Pick a reference temperature `T_ref` (often Tg or Tg+50K by convention).
3. Run the tests above before shifting.
4. Fit `a_T` (and `b_T` if justified) globally: a smooth master-curve model with one `ln a_T` per temperature, `a_T(T_ref) = 1`, residuals in log space, covariance from the Jacobian or from NumPyro posteriors (Optimistix and NumPyro: `science-suite:jax-optimization-pro`, `science-suite:numpyro-core-mastery`). Propagate the full covariance when regressing `ln a_T` on `1/T`.
5. Verify the shift factors vary smoothly and monotonically with temperature; a non-monotonic `a_T(T)` is a red flag for the thermorheological-simplicity assumption.

Worked tests, the two-process demonstration, and a global shift-factor fit with checked output: `references/tts-limits-and-shift-factors.md`.

## Further reading in this skill

- `references/tts-limits-and-shift-factors.md` — open when a master curve does not collapse, when comparing segmental and exchange activation energies, or when shift-factor uncertainty is needed.

## Delegation

For fitting the resulting master curve to a Prony series constitutive model, relaxation-spectrum inversion and empirical forms, see `science-suite:constitutive-equations`. For bond-lifetime kinetics behind the exchange-limited process, see `science-suite:transient-networks-and-can`. For LAOS and amplitude-dependent behavior that invalidates linear shifting, see `science-suite:dma-rheology`.
