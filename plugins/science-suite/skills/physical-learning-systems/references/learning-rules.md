# Learning rules: derivation, test, failure modes

Companion to `../SKILL.md`. Statements marked *derived* follow from the equations here; *tested* means the numpy example below was run with the stated seed.

## 1. Conventions

State s minimises E(s; θ) under imposed inputs. For resistor networks E = P = Σ_e G_e (ΔV_e)² (dissipated power at fixed voltages, no ½; the factor only rescales α). With current sources the state minimises the co-content ½ΣG_e ΔV_e² − ΣI_kV_k, whose derivative with respect to G at fixed V is +½(ΔV)² (envelope theorem): the rule keeps its sign and only a factor ½ changes, and a nudge is an injected current β(τ − V_out). The ΣI²/G form (Thomson's principle) treats currents as the state and cannot be paired with a voltage nudge. Both conventions are tested in section 4b. For springs E = ½ Σ_e k_e (ℓ_e − ℓ₀,e)². Cost L(θ) = ½‖s_O^F − τ‖². F = free state (inputs imposed), C = clamped state (outputs also pushed toward τ). ∂_θE is taken at fixed s.

## 2. Master rule from the envelope theorem (derived)

Define Φ(β, θ) = min_s [E(s; θ) + (β/2)‖s_O − τ‖²] with minimiser s^β.

- ∂Φ/∂β at β = 0 equals ½‖s_O^F − τ‖² = L(θ).
- ∂Φ/∂θ = ∂_θE(s^β; θ), because the nudge term does not depend on θ.
- Therefore ∇_θL = d/dβ [∂_θE(s^β; θ)] at β = 0, i.e. ∇_θL ≈ (1/β)[∂_θE(s^β) − ∂_θE(s^F)].

Gradient descent Δθ = −α∇_θL becomes

```text
Δθ_e = (α/β) [ ∂E/∂θ_e |_F − ∂E/∂θ_e |_C ]
```

Specialisations: conductance ∂_G P = (ΔV)²; stiffness ∂_k E = ½(ℓ − ℓ₀)²; rest length ∂_{ℓ₀}E = −k(ℓ − ℓ₀), giving Δℓ₀ = (αk/β)(ℓ^C − ℓ^F). The sign of the rest-length rule is easy to reverse: the rest length moves toward lengthening a bond that is longer in the clamped state. The stiffness and rest-length forms are checked against finite-difference gradients in a scalar spring network in section 4b.

Averaging the nudges ±β gives [∂_θE(s^{−β}) − ∂_θE(s^{+β})]/(2β), which removes the O(β) bias and leaves O(β²). Requirements: E is a true energy with a unique minimum, the dynamics relax to it, and couplings are reciprocal.

## 3. Node clamp (coupled learning) (derived, tested)

Let E*(c; θ) = min over s with s_O = c of E, and λ = ∂E*/∂c. At c = s_O^F, λ = 0. Clamp at c = s_O^F + η e with e = τ − s_O^F. By the envelope theorem ∂_θE(s^C) − ∂_θE(s^F) ≈ η (∂λ/∂θ)ᵀ e. Differentiating λ(s_O^F(θ); θ) = 0 gives ∂λ/∂θ = −K J, with J = ∂s_O^F/∂θ and K = ∂²E*/∂c² (positive definite). So

```text
Δθ = α Jᵀ K e        versus        −α ∇_θL = α Jᵀ e
```

The node-clamp step is the gradient preconditioned by the output stiffness K. One output: K is a positive scalar and the step is parallel to −∇L, longer by the factor K. Several outputs: with K frozen the step is exactly −∇_θ of the weighted error ½ eᵀK e, which is positive definite and vanishes together with L, so it reduces that error to first order; K rotates the step relative to −∇L, and L itself can rise. In the scan below (one 12-node graph, 300 random conductance and target draws, two outputs) the median cosine with −∇L was 0.99, the minimum −0.44, and the step raised L in 5 of 300 cases. Use the energy nudge when an exact gradient is required.

## 4. Run-tested example: resistor network (seed 0)

Checks: energy nudge equals −∇L; node clamp equals Jᵀ K e; both rules reduce the cost; scan of node-clamp alignment.

```python
import numpy as np

rng = np.random.default_rng(0)
n = 12
edges = {(i, i + 1) for i in range(n - 1)}
while len(edges) < n - 1 + 14:                         # connected graph: chain + 14 chords
    i, j = sorted(rng.choice(n, 2, replace=False))
    edges.add((int(i), int(j)))
edges = np.array(sorted(edges)); m = len(edges)
D = np.zeros((m, n)); D[np.arange(m), edges[:, 0]] = 1; D[np.arange(m), edges[:, 1]] = -1
inp, vin = np.array([0, 1]), np.array([1.0, 0.0])      # input nodes, imposed voltages

def solve(G, fixed, vals, nudge=None):
    """Minimise P = sum G dV^2 over free nodes; nudge=(nodes, targets, beta) adds (beta/2)|V - t|^2."""
    A = 2 * D.T @ (G[:, None] * D); b = np.zeros(n)
    if nudge is not None:
        nodes, t, beta = nudge
        A[nodes, nodes] += beta; b[nodes] += beta * t
    free = np.setdiff1d(np.arange(n), fixed)
    V = np.zeros(n); V[fixed] = vals
    V[free] = np.linalg.solve(A[np.ix_(free, free)], b[free] - A[np.ix_(free, fixed)] @ vals)
    return V

drops2 = lambda V: (D @ V) ** 2                        # dP/dG_e = (dV_e)^2
cost = lambda G, out, tau: 0.5 * np.sum((solve(G, inp, vin)[out] - tau) ** 2)

def fd(f, G, h=1e-6):
    g = np.zeros(m)
    for e in range(m):
        d = np.zeros(m); d[e] = h
        g[e] = (f(G + d) - f(G - d)) / (2 * h)
    return g

def ep_update(G, out, tau, beta):                      # energy nudge
    return (drops2(solve(G, inp, vin)) - drops2(solve(G, inp, vin, (out, tau, beta)))) / beta

def cl_update(G, out, tau, eta):                       # node clamp (coupled learning)
    VF = solve(G, inp, vin)
    VC = solve(G, np.concatenate([inp, out]), np.concatenate([vin, VF[out] + eta * (tau - VF[out])]))
    return (drops2(VF) - drops2(VC)) / eta

def jac(G, out, h=1e-6):                               # J = d V_out / d G
    J = np.zeros((len(out), m))
    for e in range(m):
        d = np.zeros(m); d[e] = h
        J[:, e] = (solve(G + d, inp, vin)[out] - solve(G - d, inp, vin)[out]) / (2 * h)
    return J

def hessian_K(G, out):                                 # Hessian of min_P(V_out) w.r.t. V_out
    L = D.T @ (G[:, None] * D)
    rest = np.setdiff1d(np.arange(n), np.concatenate([inp, out]))
    S = L[np.ix_(out, out)] - L[np.ix_(out, rest)] @ np.linalg.solve(L[np.ix_(rest, rest)], L[np.ix_(rest, out)])
    return 2 * S

cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
G0 = rng.uniform(0.5, 1.5, m)
for out, tau in [(np.array([n - 1]), np.array([0.8])), (np.array([n - 1, n - 2]), np.array([0.8, 0.2]))]:
    g = fd(lambda G: cost(G, out, tau), G0)
    e = tau - solve(G0, inp, vin)[out]
    u_ep, u_cl = ep_update(G0, out, tau, 1e-6), cl_update(G0, out, tau, 1e-6)
    assert np.allclose(u_ep, -g, rtol=1e-3, atol=1e-5 * np.abs(g).max())          # EP = -grad L
    pred = jac(G0, out).T @ hessian_K(G0, out) @ e
    assert np.linalg.norm(u_cl - pred) < 1e-4 * np.linalg.norm(pred)              # CL = J^T K e
    print(f"{len(out)} output(s): cos(CL, -gradL) = {cos(u_cl, -g):.3f}")

def train(out, tau, rule, steps=400, lr=0.05, **kw):
    G = G0.copy()
    for _ in range(steps):
        G = np.maximum(G + lr * rule(G, out, tau, **kw), 1e-3)                    # conductance floor
    return cost(G, out, tau)

for out, tau in [(np.array([n - 1]), np.array([0.8])), (np.array([n - 1, n - 2]), np.array([0.8, 0.2]))]:
    c0 = cost(G0, out, tau)
    print(len(out), "output(s): cost", f"{c0:.2e}", "-> EP", f"{train(out, tau, ep_update, beta=1e-3, lr=0.2):.2e}",
          "| CL", f"{train(out, tau, cl_update, eta=1e-3):.2e}")

rng2 = np.random.default_rng(5)                        # alignment scan, 2 outputs, random G and targets
cs, desc = [], []
for _ in range(300):
    G = rng2.uniform(0.2, 2.0, m); out = np.array([n - 1, n - 2]); tau = rng2.uniform(0, 1, 2)
    g = fd(lambda GG: cost(GG, out, tau), G); u = cl_update(G, out, tau, 1e-6)
    cs.append(cos(u, -g)); desc.append(u @ g < 0)
print(f"scan: cos min {min(cs):.2f} median {np.median(cs):.2f}; descent in {sum(desc)}/300")
```

Observed output (seed 0): cos 1.000 for one output and 0.981 for two; costs fall from 3.2e-03 to 1.5e-04 (EP) and 7.2e-05 (CL) for one output, from 0.21 to 5.3e-05 (EP) and 8.2e-04 (CL) for two; scan: min −0.44, median 0.99, descent in 295/300.

## 4b. Run-tested check of the stiffness, rest-length, and current-source rules (seed 7)

Scalar-displacement spring network (inputs imposed as displacements) and a resistor network driven by injected currents. Each rule, with the free-minus-clamped sign used in the master rule, is compared with a finite-difference gradient of L. The current-source case uses the co-content and an injected-current nudge; its rule is the same as the voltage-driven one up to the factor ½.

```python
import numpy as np

rng = np.random.default_rng(7)
n = 9
edges = {(i, i + 1) for i in range(n - 1)}
while len(edges) < n - 1 + 10:
    i, j = sorted(rng.choice(n, 2, replace=False)); edges.add((int(i), int(j)))
edges = np.array(sorted(edges)); m = len(edges)
D = np.zeros((m, n)); D[np.arange(m), edges[:, 0]] = 1; D[np.arange(m), edges[:, 1]] = -1
out, tau = np.array([n - 1]), np.array([0.3])

def relax(k, l0, fixed, vals, beta=0.0, I=None):
    """Minimise E = 1/2 sum k (D u - l0)^2 [- I.u] + (beta/2)|u_out - tau|^2 over the free nodes."""
    A = D.T @ (k[:, None] * D); b = D.T @ (k * l0) + (0 if I is None else I)
    A[out, out] += beta; b[out] += beta * tau
    free = np.setdiff1d(np.arange(n), fixed); u = np.zeros(n); u[fixed] = vals
    u[free] = np.linalg.solve(A[np.ix_(free, free)], b[free] - A[np.ix_(free, fixed)] @ vals)
    return u

def grad(f, x, h=1e-6):
    return np.array([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(len(x))])

beta = 1e-6
k, l0 = rng.uniform(0.5, 1.5, m), rng.uniform(-0.2, 0.2, m)

# (a) springs, inputs imposed as displacements: stiffness and rest-length rules vs finite differences
fx, fv = np.array([0, 1]), np.array([0.0, 1.0])
aF = D @ relax(k, l0, fx, fv); aC = D @ relax(k, l0, fx, fv, beta)
Lk = lambda x: 0.5 * np.sum((relax(x, l0, fx, fv)[out] - tau) ** 2)
Ll = lambda x: 0.5 * np.sum((relax(k, x, fx, fv)[out] - tau) ** 2)
dk = 0.5 * ((aF - l0) ** 2 - (aC - l0) ** 2) / beta          # -dE/dk, free minus clamped
dl = k * (aC - aF) / beta                                    # -dE/dl0, free minus clamped
assert np.allclose(dk, -grad(Lk, k), rtol=1e-3, atol=1e-5)
assert np.allclose(dl, -grad(Ll, l0), rtol=1e-3, atol=1e-5)

# (b) resistors driven by injected currents: E = 1/2 sum G dV^2 - I.V, nudge = injected current beta (tau - V_out)
I = np.zeros(n); I[1], I[2] = 1.0, 0.5
G = k
V0 = relax(G, np.zeros(m), np.array([0]), np.array([0.0]), I=I)
VC = relax(G, np.zeros(m), np.array([0]), np.array([0.0]), beta, I=I)
LG = lambda x: 0.5 * np.sum((relax(x, np.zeros(m), np.array([0]), np.array([0.0]), I=I)[out] - tau) ** 2)
rule = 0.5 * ((D @ V0) ** 2 - (D @ VC) ** 2) / beta          # same sign as the voltage-driven rule; only a factor 1/2
assert np.allclose(rule, -grad(LG, G), rtol=1e-3, atol=1e-5)
print("spring and current-source rules match finite-difference gradients")
```

## 5. Directed aging (Pashine, Hexner, Liu and Nagel, Sci. Adv. 2019; arXiv:1903.05776)

Apply the desired input and output together (clamped state only) and let the network age under that load. The clamped half of the master rule, with E = ½Σk(ℓ − ℓ₀)²:

- Stiffness: −∂E/∂k at the clamped state is −½(ℓ^C − ℓ₀)² = −ε^C/k, with ε = ½k(ℓ^C − ℓ₀)² the bond strain energy. The paper's simulations use k̇ ∝ −k(ℓ − ℓ₀)² = −2ε, valid at early times only, which differs from the clamped half of the master rule by a factor k_e. In its foam experiments aging changed both bond stiffness and geometry.
- Rest length: −∂E/∂ℓ₀ at the clamped state is +k(ℓ^C − ℓ₀), the bond tension, so ℓ₀ creeps toward the strained length ℓ^C. The paper names this second limiting case but defers it; it does not simulate it.

Directed aging keeps the clamped-state term and drops the free-state term (+∂E/∂θ at F). It needs no stored free-phase value, but without that term it is not gradient descent on L: it has no restoring term and can overshoot. The physical rule (stress-dependent bond softening, creep, or damage) is the hypothesis to test in a material. For stress-dependent bond kinetics in transient networks, the Bell form k_off(f) = k_off⁰ exp(f x_b / k_BT) describes slip bonds (lifetime falls with force); catch bonds show the opposite sign over some force range. Either could implement a local strengthening or weakening rule; whether a given material does is open.

## 6. Contrastive Hebbian, Boltzmann, Hopfield (exact statements)

- Boltzmann machine, p(s) ∝ exp(−E/T), E = −Σ_{i<j} W_ij s_i s_j: ∂ ln p_data/∂W_ij = (⟨s_i s_j⟩_clamped − ⟨s_i s_j⟩_free)/T, with the visible units clamped to data in the clamped average. This is the contrastive Hebbian form at full clamping.
- Full clamping of outputs is not a weak nudge: contrastive Hebbian learning in a deterministic energy-based network is not in general an exact cost gradient; the weak-nudge limit (equilibrium propagation) is.
- Hopfield storage: W_ij = (1/N) Σ_μ ξ_i^μ ξ_j^μ stores random ±1 patterns as minima up to about 0.138 N patterns (mean-field, N → ∞). It is a statistical-mechanics result for the Hopfield model (Amit, Gutfreund and Sompolinsky); do not transfer it to a material.

## 7. Failure modes and responses

| Failure | Cause | Response |
|---|---|---|
| Wrong-sign or stalled updates | free and clamped states in different basins (hysteresis, multistability) | reset to a fixed reference state before each F/C pair; restrict to one branch; otherwise treat as open |
| Update buried in noise | signal ∝ η | repeat and average; use ±η; raise η and accept O(η) bias |
| Divergence | learning rate × K too large (node clamp scales the step by K) | lower α; clip G or k to a positive floor |
| No improvement though gradients are fine | task unreachable: too few degrees of freedom for the constraints | add degrees of freedom or reduce tasks |
| Rule assumes reciprocity | active or non-reciprocal elements | no energy function; rules do not apply as written |
| Adaptation overlaps relaxation | bond exchange time ≈ state relaxation time | slow the adaptation or do not use a quasi-static rule |

## 8. Autodiff cross-check (JAX stack)

```python
# illustrative, not run
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

def v_out(G, D, free, fixed, vin, out):
    L = D.T @ (G[:, None] * D)
    V = jnp.zeros(L.shape[0]).at[fixed].set(vin)
    Vf = jnp.linalg.solve(L[jnp.ix_(free, free)], -L[jnp.ix_(free, fixed)] @ vin)
    return V.at[free].set(Vf)[out]

cost = lambda G, tau, *args: 0.5 * jnp.sum((v_out(G, *args) - tau) ** 2)
grad_C = jax.grad(cost)        # compare with -ep_update from section 4
```

When the relaxation of s is a finite-time dynamical process rather than an instantaneous minimisation, integrate it with Diffrax and differentiate through the solve; the local rule is then an approximation to be checked against that gradient.
