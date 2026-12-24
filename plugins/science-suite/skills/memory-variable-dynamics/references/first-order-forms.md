# First-order forms, class by class

Companion to `../SKILL.md`. For each class: the state, the equations, the initial condition, the exact or checked limit, and what to watch in a solver. Numbers marked *asserted* come from `../scripts/memory_variable_checks.py`. The catalogue of the models themselves is in [history-dependent-models](../../nonlinear-dynamics/references/history-dependent-models.md); this file does not repeat its derivations.

## 1. Linear modes (hereditary integral)

State `σ_i` (or `q_i`), N modes, `G(t) = G_∞ + Σ g_i exp(−t/τ_i)`.

| Driver | Equations | Initial condition |
|---|---|---|
| Strain rate known | `σ_i' = g_i γ' − σ_i/τ_i`, `σ = G_∞ γ + Σ σ_i`; step Δγ: `σ_i += g_i Δγ` | `σ_i(t0) = ∫ g_i exp(−(t0−s)/τ_i) dγ(s)` over the earlier history; 0 after a long rest at constant γ |
| Strain measured | `q_i' = (γ − q_i)/τ_i`, `σ_i = g_i (γ − q_i)` | `q_i(t0) = γ(t0)` after a long rest |
| Stress applied (creep; compliance series with retardation times `τ_i`, which are not the `τ_i` of `G(t)`) | `γ_i' = (J_i σ − γ_i)/τ_i`, `γ = J_0 σ + Σ γ_i + (1/η) ∫ σ dt` | `γ_i(t0) = J_i σ(t0)` after a long rest at constant σ; 0 if unloaded |

The `q` form needs neither the derivative of noisy data nor a jump rule: `q` is continuous, `σ_i` jumps because `γ` does. Both forms agree with the quadrature of the hereditary integral to below 1e-12 relative (*asserted*, 5 modes, smooth history plus a step).

**Exact update** for piecewise-linear strain over a step `h`: `σ_i ← e σ_i + g_i τ_i (1 − e) Δγ/h`, `e = exp(−h/τ_i)`; it matched ODE integration to 4e-14 over 40 random pieces (*asserted*). It has no stability limit in `h`, so it is the right form when `τ_min ≪ h`. A step in strain needs its own impulse term, because `h = 0` is excluded.

```python
# illustrative, not run: differentiable exact update with jax.lax.scan (piecewise-linear strain, h > 0)
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

def prony_stress(t, gam, g_inf, g, tau):
    h, dg = jnp.diff(t)[:, None], jnp.diff(gam)[:, None]
    e = jnp.exp(-h / tau)
    inc = g * tau * (1.0 - e) * dg / h

    def step(s, xs):
        s = xs[0] * s + xs[1]
        return s, s

    _, s_all = jax.lax.scan(step, jnp.zeros_like(tau), (e, inc))
    s_all = jnp.vstack([jnp.zeros_like(tau), s_all])
    return g_inf * gam + s_all.sum(1)
```

## 2. Structure parameter, damage, ratchets

- **Structure** `λ' = k_b (1 − λ) − k_d |γ'| λ`: `[0, 1]` is invariant for `k_b, k_d ≥ 0` (at `λ = 0` the rate is `k_b ≥ 0`, at `λ = 1` it is `−k_d |γ'| ≤ 0`). With constant rates on a piece the exact update is `λ ← λ_ss + (λ − λ_ss) exp(−(k_b + k_d |γ'|) h)`, which cannot leave the interval; an explicit step can. Keep the absolute value: a form linear in `γ'` turns breakdown into build-up on reversal.
- **Damage** `D' = r(D, input) ≥ 0`: irreversible; no `D` can decrease unless a healing term is added. The rate law is a closure to test. Parametrise `D = sigmoid(u)` or integrate `ln` of a positive quantity to keep bounds.
- **Maximum-extremum memory** (Mullins-type): `m(t) = max over s ≤ t of W(s)`. As an ODE `m' = W'` when `W ≥ m` and `W' > 0`, else `0`; the switch is non-smooth. Restart the solver at the switch or use a smooth surrogate and report which.

## 3. Fictive-temperature modes (TNM-type)

State `δ_i`, `δ = Σ δ_i`; equilibrium `δ_eq(T) = Δα T` (set `Δα = 1`); weights `w_i`, `Σ w_i = 1`:

`δ_i' = −(δ_i − w_i δ_eq(T)) / (τ_i Θ)`, `Θ = exp(−a [x (T − T_ref) + (1 − x)(T_f − T_ref)])`, `T_f = δ/Δα`.

`Θ` is the first-order expansion of the Arrhenius form in the catalogue: `Δh/(R T) ≈ Δh/(R T_ref) − a (T − T_ref)` with `a = Δh/(R T_ref²)`, valid for `|T − T_ref| ≪ T_ref`. `x = 1` removes the structure dependence; `a = 0` gives the linear model with fixed `τ_i`. All modes share `Θ`, so `ξ = ∫ dt/Θ` is a clock in which the equations are linear; see [kovacs-and-nonlinearity](kovacs-and-nonlinearity.md) for what that implies. A mode-wise variant (`T_f,i = δ_i/w_i`) has no common clock.

## 4. Rate-and-state

State `θ` (contact age), friction `μ = μ0 + a ln(V/V0) + b ln(V0 θ/D_c)` (`a`, `b` are the friction parameters here, not the TNM `a` above). Two standard state laws:

- aging law `θ' = 1 − Vθ/D_c`: `θ` grows linearly at rest (healing);
- slip law `θ' = −(Vθ/D_c) ln(Vθ/D_c)`: no change at rest, evolution only with slip.

Both have `θ_ss = D_c/V`. In a quasi-static spring-slider with load-point speed `V_lp`, stiffness `k`, shear stress `S` and normal stress `σ_n`: `S' = k (V_lp − V)`, `V = V0 exp[(S/σ_n − μ0 − b ln(V0 θ/D_c))/a]`. The exponential makes it stiff at slip onset: use an implicit solver or integrate `ln V` and `ln θ`. Equations only; not run here.

## 5. Power-law and fractional kernels as modes

A completely monotone kernel is `∫ μ(r) exp(−r t) dr`; discretise on `r_k` (log-spaced, spacing `Δ = Δln r`): `g_k = μ(r_k) r_k Δ`, `τ_k = 1/r_k`. Dropped cells below the first mode carry an elastic term, added to `G_∞`.

| Kernel | `μ(r)` | Tail below `r_lo = r_min e^(−Δ/2)` |
|---|---|---|
| Springpot `c t^(−α)/Γ(1−α)` | `A r^(α−1)`, `A = c sin(πα)/π` | `A r_lo^α / α` |
| Fractional Maxwell `E E_α(−t^α)` | `E K_α(r)` (catalogue §6) | `E sin(πα)/π · r_lo^α / α` |

*Asserted:* springpot, α = 0.5, 3 modes per decade, 25 modes from `r = 1e-4` to `1e4`, `t` in `[0.01, 100]`: relative error 8e-4 with the tail, 9e-2 without. Fractional Maxwell, 4 modes per decade over 10 decades from `r = 1e-6`, `t` in `[0.05, 2]`: 3e-4 (α = 0.3), 6e-6 (0.5), 6e-4 (0.8); the density needed depends on α, so report the error for your α. The fast end is cheap (`r_max t_min ≫ 1`); the slow end sets the error. Grünwald–Letnikov and L1 schemes store the whole history (O(n²)) and have no ODE form.

## 6. Hysteron arrays

State `s_k ∈ {±1}`, update `s_k ← +1 if u ≥ α_k, −1 if u ≤ β_k, else unchanged`. This is a discrete map, not a vector field. Options: (i) scan the map over the sampled input; (ii) a bistable ODE element (fold form in the catalogue §3), rate dependent, whose quasi-static limit is the relay; (iii) fit the non-negative weights on a threshold grid by NNLS (catalogue §3), which is linear in the weights. Gradients with respect to thresholds are zero almost everywhere. Return-point-memory tests and what interactions break: [memory-protocols](../../physical-learning-systems/references/memory-protocols.md) §1.

## 7. Solver sketches (illustrative, not run)

API read from the documentation pages, not executed here. Diffrax 0.7.2 (PyPI, 2026-02-18; `diffeqsolve`, `Kvaerno5`, `PIDController`, `Event` pages at docs.kidger.site/diffrax/api). Julia: DifferentialEquations 8.1.1, DiffEqCallbacks 4.20.0, OrdinaryDiffEq 7.8.2 are the latest in the General registry; the docs pages are docs.sciml.ai/DiffEqDocs/stable (callbacks, ODE solvers). A locked environment may differ `[verify]`.

```python
# illustrative, not run: TNM-type modes in Diffrax, hold until the total deviation reaches zero (terminal event)
import diffrax as dfx
import jax
import jax.numpy as jnp
import optimistix as optx

jax.config.update("jax_enable_x64", True)

def rhs(t, d, args):                                  # temperatures measured from T_ref = T2
    temp, w, tau, a, x = args
    return -(d - w * temp) / (tau * jnp.exp(-a * (x * temp + (1 - x) * d.sum())))

def solve(d0, t1, args, saveat, event=None):
    return dfx.diffeqsolve(
        dfx.ODETerm(rhs), dfx.Kvaerno5(), 0.0, t1, 0.01, d0, args=args, saveat=saveat,
        stepsize_controller=dfx.PIDController(rtol=1e-8, atol=1e-10), event=event, max_steps=100_000)

w, tau, a, x, T0, T1 = jnp.array([0.5, 0.5]), jnp.array([1.0, 100.0]), 0.5, 0.5, 1.0, -1.0
event = dfx.Event(lambda t, y, args, **kw: y.sum(), optx.Newton(1e-8, 1e-8, optx.rms_norm))
hold = solve(w * T0, jnp.inf, (T1, w, tau, a, x), dfx.SaveAt(t1=True), event)   # t1 = hold.ts[0]; state hold.ys[0]
rec = solve(hold.ys[0], 1100.0, (0.0, w, tau, a, x), dfx.SaveAt(ts=jnp.logspace(-2, 3, 200)))
response = rec.ys.sum(1)
```

`max_steps` defaults to 4096 and `throw=True`; a long window with an explicit solver exceeds it. Gradients through the event time were not checked `[verify]`. For known input jumps wrap the controller: `dfx.ClipStepSizeController(dfx.PIDController(...), jump_ts=...)` (documented on the step-size and interpolation pages).

```julia
# illustrative, not run: the same hold and recovery in DifferentialEquations.jl
import DifferentialEquations as DE
import DiffEqCallbacks as CB   # PresetTimeCallback(tstops, affect!) for strain steps: sigma_i += g_i * dgamma

function modes!(dd, d, p, t)
    temp, w, tau, a, x = p
    shift = exp(-a * (x * temp + (1 - x) * sum(d)))   # scalar, kept outside @. (which would broadcast sum)
    @. dd = -(d - w * temp) / (tau * shift)
end
w, tau, a, x = [0.5, 0.5], [1.0, 100.0], 0.5, 0.5
cond(u, t, integrator) = sum(u)                       # zero when the total reaches its T2 equilibrium
affect!(integrator) = DE.terminate!(integrator)
solver = DE.Rodas5P()                                 # `[verify]` qualified name; the docs recommend Rodas5P at medium tolerances (above about 1e-8)
hold = DE.solve(DE.ODEProblem(modes!, w .* 1.0, (0.0, 1e4), (-1.0, w, tau, a, x)), solver;
                callback = DE.ContinuousCallback(cond, affect!), reltol = 1e-7, abstol = 1e-10)
rec = DE.solve(DE.ODEProblem(modes!, hold.u[end], (0.0, 1100.0), (0.0, w, tau, a, x)), solver;
               saveat = 10 .^ range(-2, 3, length = 200), reltol = 1e-7, abstol = 1e-10)
response = sum.(rec.u)
```

Do not change parameters inside a callback of a stiff solver without checking the docs for cached Jacobians `[verify]`; two solves, as above, avoid the question.
