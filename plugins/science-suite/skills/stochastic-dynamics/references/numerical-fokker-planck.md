# Numerical Fokker-Planck: py-pde and DOLFINx examples

Moved out of `SKILL.md` to keep it lean. The tool-selection table stays in `SKILL.md`. The code is an unrun template for the named packages (`py-pde`, DOLFINx); check the current API of the
installed version before relying on it.

### Time-dependent FP with `py-pde`

Overdamped FP in 2D: `∂ₜ P = -∇·(μF P) + D ∇²P` with a scalar drift `F = -∇U`.

```python
from pde import PDE, ScalarField, CartesianGrid

# Explicit steps need dt < dx / max|F|. The cubic drift is 120 at x = 5 and gives NaN there; at 2.5 it is 13.
grid = CartesianGrid([[-2.5, 2.5], [-2.5, 2.5]], [64, 64], periodic=False)
P0   = ScalarField.from_expression(grid, "exp(-(x**2+y**2)/0.2) / (0.2*pi)")  # initial delta-ish

# U(x,y) = -x^2/2 + x^4/4 + y^2/2  (double well in x, harmonic in y)
# F = -grad U = (x - x^3, -y); FP = -div(F*P) + D*lap(P)
eq = PDE(
    {"P": "-d_dx((x - x**3) * P) + d_dy(y * P) + 0.1 * laplace(P)"},
    bc={"value": 0},   # Dirichlet=0 on all sides
)
result = eq.solve(P0, t_range=5.0, dt=1e-3, tracker=None)
assert abs(result.integral - 1) < 1e-3   # almost no probability reaches the absorbing walls
```

`py-pde` exposes `d_dx`, `d_dy`, `laplace`, `divergence`, `gradient` as operator shorthand. For non-Cartesian geometries use `PolarGrid`, `CylindricalSymGrid`, `SphericalSymGrid`. See `numerical-methods-implementation` for the full `py-pde` interface.

### Irregular domains with `DOLFINx` (FEniCSx)

For geometries that a structured grid cannot express — curved boundaries, spatially-varying drift/diffusion — use DOLFINx with implicit Euler + Lagrange elements. Weak form: `∂ₜP = -∇·(F P) + D ΔP`. For reactive extensions, switch to `NonlinearProblem` + SNES. Full DOLFINx catalog: `numerical-methods-implementation`.

### Stationary distribution via the generator eigenproblem

The stationary FP solution (periodic or no-flux boundaries only; with absorbing boundaries, as in the example above, the leading mode decays and there is no stationary state) is the zero-eigenvalue eigenvector of `L†`. Discretize as sparse matrix, solve for the smallest-magnitude eigenvalue with `scipy.sparse.linalg.eigs(Ldag, k=1, sigma=1e-6)` (a mass-conserving `L†` is exactly singular, so `sigma=0.0` fails in shift-invert; eigenvalues have Re ≤ 0, so a small positive shift is safe), or replace one row of `L†` with the normalization constraint ΣP·dx = 1 and solve the linear system. Works in 2D via `kron` of 1D operators, or via `DOLFINx` + `slepc4py` for unstructured meshes. Julia: `ArnoldiMethod.jl` or `KrylovKit.jl` on `SparseMatrixCSC`.
