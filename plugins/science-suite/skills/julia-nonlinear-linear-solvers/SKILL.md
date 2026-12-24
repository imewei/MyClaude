---
name: julia-nonlinear-linear-solvers
description: Solve nonlinear systems, linear systems and boundary-value problems in Julia with NonlinearSolve.jl, LinearSolve.jl, Krylov.jl and BoundaryValueDiffEq.jl. Covers algorithm choice, return-code checks, factorization reuse, matrix-free and preconditioned Krylov methods, Newton-Krylov, and MIRK versus shooting for BVPs. Use when finding roots or steady states, solving Ax = b repeatedly or at large scale, or solving two-point boundary-value problems in Julia.
disable-model-invocation: true
---

# Julia Nonlinear, Linear and Boundary-Value Solvers

## Expert Agent

- **`julia-pro`**: Julia language and SciML specialist.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/julia-pro.md`
  - *Capabilities*: Solver selection, type stability, sensitivity analysis.

## Which tool

| Problem | Tool |
|---------|------|
| `F(u, p) = 0` | NonlinearSolve.jl `NonlinearProblem` |
| Scalar root with a sign-changing bracket | `IntervalNonlinearProblem` |
| Residuals outnumber unknowns | `NonlinearLeastSquaresProblem` |
| `A x = b` | LinearSolve.jl |
| `A` only available as a product `v -> A v` | Krylov.jl |
| Conditions at both ends of an interval | BoundaryValueDiffEq.jl `BVProblem` |
| Minimize a scalar objective | [Optimization Patterns](../optimization-patterns/SKILL.md) |

For large sparse Jacobians, see Jacobian sparsity in [Differential Equations](../differential-equations/SKILL.md).

`solve` does not throw when it fails to converge. Always check `successful_retcode(sol)`, then the residual.

## Nonlinear systems

```julia
using NonlinearSolve

f(u, p) = u .* u .- p
prob = NonlinearProblem(f, [1.0, 1.0], 2.0)
sol = solve(prob; abstol = 1e-12, reltol = 1e-12)     # default polyalgorithm

@assert SciMLBase.successful_retcode(sol)
@assert eltype(sol.u) == Float64
@assert all(isapprox.(sol.u, sqrt(2.0); atol = 1e-10))

# Repeated solves in a parameter sweep: reuse the cache
cache = init(prob, NewtonRaphson(); abstol = 1e-12)
for p in (3.0, 4.0)
    reinit!(cache, [1.0, 1.0]; p)
    s = solve!(cache)
    @assert SciMLBase.successful_retcode(s) && s.u[1] ≈ sqrt(p)
end

# Bracketed scalar root
br = solve(IntervalNonlinearProblem((u, p) -> u^2 - p, (0.0, 2.0), 2.0))
@assert br.u isa Float64 && br.u ≈ sqrt(2.0)
```

| Algorithm | Use |
|-----------|-----|
| default (omit) | Start here: tries fast methods, then robust ones |
| `NewtonRaphson()` | Good initial guess, cheap Jacobian |
| `TrustRegion()` | Poor initial guess or ill-conditioned Jacobian |
| `Broyden()`, `Klement()` | Jacobian too costly to form each step |
| `DFSane()` | Derivative-free spectral method |
| `SimpleNewtonRaphson()` | Tiny problems inside hot loops or kernels |

The element type of `u0` sets the precision of the whole solve: a `Float32` guess gives a `Float32` solve even with `Float64` parameters.

For least squares, build `NonlinearLeastSquaresProblem(resid, θ0, data)` and solve with `LevenbergMarquardt()` or `GaussNewton()`.

## Linear systems

```julia
using LinearSolve, LinearAlgebra

A = [4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0]
b = [1.0, 2.0, 3.0]
cache = init(LinearProblem(A, b), LUFactorization())
x1 = copy(solve!(cache).u)            # factorizes
cache.b = [3.0, 2.0, 1.0]
x2 = copy(solve!(cache).u)            # reuses the factorization

@assert eltype(x1) == Float64
@assert x1 ≈ [4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0] \ b
@assert x2 ≈ [4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0] \ [3.0, 2.0, 1.0]
```

After the matrix changes, assign it (`cache.A = Anew`). An in-place edit of `cache.A` is not reliably detected.

A successful return code does not prove the system was solvable: the default algorithm returns `Success` with a least-squares answer for the singular, inconsistent system `[1 1; 1 1] x = [1, 2]`. Check `norm(A * sol.u - b)`.

| Structure of `A` | Algorithm |
|------------------|-----------|
| Unknown | omit, the default picks from size and type |
| General dense | `LUFactorization()` |
| Symmetric positive definite | `CholeskyFactorization()` |
| Ill-conditioned or least squares | `QRFactorization()`, `SVDFactorization()` for rank deficiency |
| Sparse | `KLUFactorization()` (circuit-like), `UMFPACKFactorization()` (general) |
| Large, iterative | `KrylovJL_CG()`, `KrylovJL_MINRES()`, `KrylovJL_GMRES()` |

Algorithms with `32Mixed` in the name (for example `RF32MixedLUFactorization`, `MKL32MixedLUFactorization`, `CUDAOffload32MixedLUFactorization`) factorize in `Float32`. They need explicit user authorization and a `Float64` comparison.

## Krylov methods

| Matrix | Method | Note |
|--------|--------|------|
| Symmetric positive definite | CG | Short recurrence, fixed memory |
| Symmetric indefinite | MINRES | Saddle points, shifted operators |
| Nonsymmetric | GMRES | Memory grows per iteration unless restarted |
| Nonsymmetric, memory-bound | BiCGSTAB | Fixed memory, convergence can be erratic |
| Rectangular (least squares) | LSQR, LSMR | Needs `v -> A' v` too |

Use a direct factorization while it fits in memory. Switch to Krylov when fill-in is too large or `A` is matrix-free, and expect to need a preconditioner.

Default tolerances are about `sqrt(eps)` (1.5e-8 relative), so set them for reference solutions. In LinearSolve, `maxiters` defaults to `length(b)`.

Matrix-free with Krylov.jl needs only `size`, `eltype` and `mul!`:

```julia
using Krylov, LinearAlgebra

struct Laplacian1D
    n::Int
end
Base.size(L::Laplacian1D) = (L.n, L.n)
Base.size(L::Laplacian1D, i::Int) = L.n
Base.eltype(::Laplacian1D) = Float64
function LinearAlgebra.mul!(y::AbstractVector, L::Laplacian1D, x::AbstractVector)
    for i in 1:L.n
        y[i] = 2x[i] - (i > 1 ? x[i-1] : 0.0) - (i < L.n ? x[i+1] : 0.0)
    end
    return y
end

n = 100
b = ones(n)
x, stats = cg(Laplacian1D(n), b; atol = 0.0, rtol = 1e-12, itmax = 10n)

@assert stats.solved
@assert eltype(x) == Float64
@assert x ≈ [i * (n + 1 - i) / 2 for i in 1:n]     # exact solution
```

Preconditioned GMRES through LinearSolve. Pass `precs`, a function `(A, p) -> (Pl, Pr)`; `Pl` must support `ldiv!`:

```julia
using LinearSolve, LinearAlgebra, SparseArrays

n = 200
d = collect(range(1.0, 1e4; length = n))           # badly scaled diagonal
A = spdiagm(-1 => fill(-0.5, n - 1), 0 => d, 1 => fill(-0.2, n - 1))
b = ones(n)
prob = LinearProblem(A, b)

plain = solve(prob, KrylovJL_GMRES(); reltol = 1e-12, abstol = 0.0, maxiters = 1000)
jacobi(A, p) = (Diagonal(diag(A)), I)
prec  = solve(prob, KrylovJL_GMRES(; precs = jacobi); reltol = 1e-12, abstol = 0.0,
              maxiters = 1000)

@assert SciMLBase.successful_retcode(plain) && SciMLBase.successful_retcode(prec)
@assert eltype(prec.u) == Float64
@assert norm(A * prec.u - b) / norm(b) < 1e-10
@assert prec.iters < plain.iters
```

### Newton-Krylov

For large nonlinear systems, give Newton an iterative linear solver and do not form the Jacobian:

```julia
using NonlinearSolve, LinearSolve

function f!(du, u, p)
    n = length(u)
    for i in 1:n
        left = i > 1 ? u[i-1] : 0.0
        right = i < n ? u[i+1] : 0.0
        du[i] = 2u[i] - left - right + p * u[i]^3 - 1.0
    end
    return nothing
end

prob = NonlinearProblem(f!, zeros(50), 0.1)
alg = NewtonRaphson(; linsolve = KrylovJL_GMRES(), concrete_jac = Val(false))
sol = solve(prob, alg; abstol = 1e-10)

r = similar(sol.u)
f!(r, sol.u, 0.1)
@assert SciMLBase.successful_retcode(sol)
@assert eltype(sol.u) == Float64
@assert maximum(abs, r) < 1e-8
```

## Boundary-value problems

| Method | Use |
|--------|-----|
| `MIRK4()` (also 2, 3, 5, 6) | Default choice: collocation over the whole mesh, `dt` sets the initial mesh |
| `RadauIIa5()`, `LobattoIIIa5()` | Stiff BVPs |
| `Shooting(Vern7())` | Smooth, non-stiff, well-conditioned problems |
| `MultipleShooting(k, Vern7())` | Single shooting diverges on a long or unstable interval |

`bc!` receives the solution object, so evaluate it at a time (`u(t)`), not by mesh index.

```julia
using BoundaryValueDiffEq, OrdinaryDiffEq

# u'' = -u, u(0) = 0, u(pi/2) = 1  ->  u = sin(t)
f!(du, u, p, t) = (du[1] = u[2]; du[2] = -u[1]; nothing)
function bc!(res, u, p, t)
    res[1] = u(0.0)[1]
    res[2] = u(pi / 2)[1] - 1.0
    return nothing
end
prob = BVProblem(f!, bc!, [0.0, 0.0], (0.0, pi / 2))

mirk = solve(prob, MIRK4(); dt = 0.05, abstol = 1e-10)
shoot = solve(prob, Shooting(Vern7()); abstol = 1e-12, reltol = 1e-12)

for sol in (mirk, shoot)
    @assert SciMLBase.successful_retcode(sol)
    @assert eltype(sol(1.0)) == Float64
    @assert abs(sol(1.0)[1] - sin(1.0)) < 1e-7
end
```

When each condition involves one end only, use `TwoPointBVProblem(f!, (bca!, bcb!), u0, tspan; bcresid_prototype = (zeros(1), zeros(1)))` with `bca!(res, ua, p)` and `bcb!(res, ub, p)` for a sparser Jacobian.

The guess `u0` may be a function of `(p, t)`. Nonlinear BVPs can have several solutions, and the guess selects one.

## Checklist

- [ ] `u0`, `p`, `b` and `A` are `Float64` / `ComplexF64`
- [ ] Return code and residual checked after every solve
- [ ] Tolerances set explicitly where the result is used as a reference
- [ ] No `32Mixed` algorithm without authorization
- [ ] Factorization or solver cache reused in sweeps
- [ ] BVP result checked on a refined mesh or a tighter tolerance

Tested with NonlinearSolve 4.19.1, LinearSolve 3.87.0, Krylov 0.10.13 and BoundaryValueDiffEq 5.21.0 on Julia 1.13.5 (environment resolved for 1.12). Add the packages you use, including `SparseArrays`, to your project before `using` them.
