# Quantum Computing with JAX

## QAOA (Quantum Approximate Optimization Algorithm)

Solve combinatorial optimization problems:

Cirq is not JAX-traceable, so a circuit that `jax.grad` differentiates is written as a statevector:

```python
import jax
import jax.numpy as jnp
import optax

jax.config.update("jax_enable_x64", True)

def apply_1q(gate, psi, q):
    """Apply a 2x2 gate to qubit q of a state of shape (2,) * n_qubits."""
    return jnp.moveaxis(jnp.tensordot(gate, psi, axes=(1, q)), 0, q)

def expected_cut(params, edges, n_qubits):
    """QAOA for MaxCut: <C> = sum over edges of (1 - <Z_i Z_j>) / 2."""
    bits = jnp.indices((2,) * n_qubits)
    cut = sum((bits[i] != bits[j]).astype(jnp.float64) for i, j in edges)
    psi = jnp.full((2,) * n_qubits, 2 ** (-n_qubits / 2), dtype=jnp.complex128)  # superposition

    for gamma, beta in params.reshape(-1, 2):  # p layers of cost + mixer Hamiltonians
        psi = jnp.exp(-1j * gamma * cut) * psi
        c, s = jnp.cos(beta), -1j * jnp.sin(beta)
        for q in range(n_qubits):
            psi = apply_1q(jnp.array([[c, s], [s, c]]), psi, q)  # rx(2 beta)

    return jnp.sum(jnp.abs(psi) ** 2 * cut)

# Example: ring of 4 nodes, labelled 0..n-1 (maximum cut 4)
edges, n_qubits, p_layers = ((0, 1), (1, 2), (2, 3), (3, 0)), 4, 3

# Adam minimizes, so negate: MaxCut maximizes the cut
loss_and_grad = jax.jit(jax.value_and_grad(lambda p: -expected_cut(p, edges, n_qubits)))
params = jax.random.uniform(jax.random.PRNGKey(0), (2 * p_layers,)) * 2 * jnp.pi
optimizer = optax.adam(0.01)
opt_state = optimizer.init(params)

for step in range(1000):
    loss, grads = loss_and_grad(params)
    updates, opt_state = optimizer.update(grads, opt_state)
    params = optax.apply_updates(params, updates)
```

## Quantum Machine Learning

Variational quantum classifier:

```python
from flax import nnx

def ry(a):
    return jnp.array([[jnp.cos(a / 2), -jnp.sin(a / 2)], [jnp.sin(a / 2), jnp.cos(a / 2)]])

def rz(a):
    return jnp.diag(jnp.array([jnp.exp(-0.5j * a), jnp.exp(0.5j * a)]))

class QuantumClassifier(nnx.Module):
    def __init__(self, n_qubits=4, n_layers=3, *, rngs: nnx.Rngs):
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Variational parameters
        self.theta = nnx.Param(jax.random.normal(rngs(), (n_layers, n_qubits)))
        self.phi = nnx.Param(jax.random.normal(rngs(), (n_layers, n_qubits)))

    def __call__(self, x):
        """x: classical input features"""
        n = self.n_qubits
        bits = jnp.indices((2,) * n)
        psi = jnp.zeros((2,) * n, dtype=jnp.complex128).at[(0,) * n].set(1.0)

        # Feature encoding (angle encoding)
        for q in range(n):
            psi = apply_1q(ry(x[q % len(x)]), psi, q)

        # Variational layers
        for layer in range(self.n_layers):
            # Rotation layer
            for q in range(n):
                psi = apply_1q(rz(self.phi[layer, q]) @ ry(self.theta[layer, q]), psi, q)

            # Entangling layer: CNOT(q, q + 1)
            for q in range(n - 1):
                psi = jnp.where(bits[q] == 1, jnp.flip(psi, axis=q + 1), psi)

        # Sum of the <Z_q>, then classical post-processing
        z_total = jnp.sum(jnp.abs(psi) ** 2 * jnp.sum(1 - 2 * bits, axis=0))
        return jnp.tanh(z_total)

# Training
model = QuantumClassifier(rngs=nnx.Rngs(0))

def loss_fn(model, x, y):
    pred = jax.vmap(model)(x)
    return jnp.mean((pred - y)**2)

optimizer = nnx.Optimizer(model, optax.adam(0.01), wrt=nnx.Param)

for epoch in range(1000):
    loss, grads = nnx.value_and_grad(loss_fn)(model, x_train, y_train)
    optimizer.update(model, grads)
```

## Error Mitigation

Zero-noise extrapolation:

```python
def zero_noise_extrapolation(circuit, noise_factors=[1.0, 1.5, 2.0]):
    """
    Run circuit at different noise levels and extrapolate to zero noise
    """
    expectations = []

    for factor in noise_factors:
        # Scale noise by factor (pulse stretching)
        noisy_circuit = scale_noise(circuit, factor)
        result = execute_on_hardware(noisy_circuit)
        expectations.append(result)

    # Polynomial extrapolation to zero
    poly = jnp.polyfit(jnp.asarray(noise_factors), jnp.asarray(expectations), deg=2)
    zero_noise_value = jnp.polyval(poly, 0.0)

    return zero_noise_value
```
