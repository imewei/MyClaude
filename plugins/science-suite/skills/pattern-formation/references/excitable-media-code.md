# Excitable-Media Code

Reference for **pattern-formation**: code moved out of `SKILL.md` to keep the skill lean. The Julia block was run as written (`dx = 0.5`, 20 000 unknowns): about 12 minutes on a CPU, so use a coarser grid such as `dx = 5` while developing. It needs `DomainSets` and `OrdinaryDiffEqStabilizedRK` in the project (`@pinn` has both). The Python block was not run.

## FitzHugh-Nagumo (Julia + MethodOfLines.jl)

```julia
using ModelingToolkit, MethodOfLines, DomainSets, OrdinaryDiffEq
using OrdinaryDiffEqStabilizedRK   # ROCK2 lives in this sub-package

@parameters t x y D_u D_v a b epsilon
@variables u(..) v(..)
Dt = Differential(t); Dx = Differential(x); Dy = Differential(y)

eqs = [
    Dt(u(t,x,y)) ~ D_u*(Dx(Dx(u(t,x,y))) + Dy(Dy(u(t,x,y)))) +
                   u(t,x,y) - u(t,x,y)^3 - v(t,x,y),
    Dt(v(t,x,y)) ~ D_v*(Dx(Dx(v(t,x,y))) + Dy(Dy(v(t,x,y)))) +
                   epsilon*(u(t,x,y) - a*v(t,x,y) - b)
]

domains = [t in Interval(0.0, 100.0),
           x in Interval(0.0, 50.0),
           y in Interval(0.0, 50.0)]

# Initial conditions and periodic boundaries (illustrative values)
bcs = [u(0,x,y) ~ 0.1*cos(2pi*x/50)*cos(2pi*y/50),
       v(0,x,y) ~ 0.0,
       u(t,0,y) ~ u(t,50,y), u(t,x,0) ~ u(t,x,50),
       v(t,0,y) ~ v(t,50,y), v(t,x,0) ~ v(t,x,50)]
ps = [D_u, D_v, a, b, epsilon]  # symbolic parameters; their values go in initial_conditions below (ModelingToolkit 11 PDESystem)

# Compile time grows steeply with the grid: about a minute for a step of 5.0, over 20 minutes for 0.5. Start coarse.
discretization = MOLFiniteDifference([x => 0.5, y => 0.5], t)
@named pdesys = PDESystem(eqs, bcs, domains, [t,x,y],
                          [u(t,x,y), v(t,x,y)], ps;
                          initial_conditions = Dict(D_u => 1.0, D_v => 10.0, a => 0.5, b => 0.1, epsilon => 0.1))
# discretize() returns a DAEProblem here, which ROCK2 rejects: compile to an explicit ODE instead
odesys, tspan = symbolic_discretize(pdesys, discretization)
prob = ODEProblem(mtkcompile(odesys), [], tspan)
sol = solve(prob, ROCK2(), saveat=1.0)

# Periodic grid: index 1 stands for the last point and is not filled in, so drop it
U = sol[u(t,x,y)][:, 2:end, 2:end]   # time x X x Y
V = sol[v(t,x,y)][:, 2:end, 2:end]
```

## Tip Tracking via Contour Intersection

```python
import jax
import jax.numpy as jnp
from skimage.measure import find_contours

jax.config.update("jax_enable_x64", True)

def track_spiral_tip(U, V, u_thresh, v_thresh):
    """Locate spiral tip as intersection of iso-contours."""
    contours_u = find_contours(U, u_thresh)
    contours_v = find_contours(V, v_thresh)
    # Find closest point between the two contour sets
    min_dist = float('inf')
    tip = None
    for cu in contours_u:
        for cv in contours_v:
            dists = jnp.sqrt((cu[:, None, 0] - cv[None, :, 0])**2
                           + (cu[:, None, 1] - cv[None, :, 1])**2)
            idx = jnp.unravel_index(jnp.argmin(dists), dists.shape)
            d = dists[idx]
            if d < min_dist:
                min_dist = d
                tip = cu[idx[0]]
    return tip
```
