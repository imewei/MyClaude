---
name: training-diagnostics
disable-model-invocation: true
description: Diagnose and resolve neural network training failures through systematic analysis of gradient pathologies, loss curves, and convergence issues. Use when encountering vanishing/exploding gradients, dead ReLU neurons, loss anomalies (NaN, spikes, plateaus), overfitting/underfitting patterns, or when debugging training scripts requiring systematic troubleshooting.
---

# Training Diagnostics

> **Precision.** Call `torch.set_default_dtype(torch.float64)` before building modules or tensors. The snippets below are fragments and assume it.

## Expert Agent

For diagnosing neural network training failures, gradient pathologies, and convergence issues, delegate to:

- **`neural-network-master`**: Deep learning training dynamics, diagnostics, and troubleshooting.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/neural-network-master.md`

## Julia Equivalent

For training diagnostics in Julia (Lux.jl, Zygote/Enzyme debugging), see the `julia-training-diagnostics` skill.

## Quick Reference

| Symptom | Cause | Fix |
|---------|-------|-----|
| Loss = NaN | Exploding gradients | Gradient clipping |
| Slow decrease | Vanishing gradients | ReLU + residuals |
| Low train, high val | Overfitting | Dropout, weight decay |
| High train + val | Underfitting | More capacity |
| Loss spike | High LR | Reduce LR, clip grads |
| Plateau | Saddle point | Cyclical LR |
| >50% zero activations | Dead ReLU | Leaky ReLU |

## Gradient Pathologies

### Vanishing (<1e-7 in early layers)

```python
# ReLU + residuals + He init + batch norm
activation = nn.ReLU()
def forward(self, x): return x + self.block(x)
nn.init.kaiming_normal_(layer.weight, mode='fan_in')
self.bn = nn.BatchNorm1d(features)
```

### Exploding (>100, NaN loss)

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer = torch.optim.Adam(params, lr=1e-4)  # Smaller LR
layer = torch.nn.utils.spectral_norm(nn.Linear(in_f, out_f))
```

### Dead ReLU (>50% zeros)

```python
activation = nn.LeakyReLU(0.01)  # or nn.PReLU()
layer.bias.data.fill_(0.01)
```

## Loss Curves

### Overfitting (train↓, val↑)

```python
self.dropout = nn.Dropout(p=0.5)
optimizer = torch.optim.Adam(params, weight_decay=1e-4)
if val_loss < best_loss:  # start with best_loss = float("inf"), patience_counter = 0
    best_loss, patience_counter = val_loss, 0
else:
    patience_counter += 1
    if patience_counter >= patience: break
```

### Underfitting (both high)
- Increase capacity
- Train longer
- Reduce regularization

### Spikes

```python
torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
lr = base_lr * min(step / warmup_steps, 1.0)  # Warmup
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
```

### Plateaus

```python
scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, 1e-4, 1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10)
optimizer = torch.optim.SGD(params, lr=0.01, momentum=0.9)
```

## Diagnostics

```python
def diagnose_gradients(model, data_loader, criterion):
    inputs, targets = next(iter(data_loader))
    loss = criterion(model(inputs), targets)
    model.zero_grad(); loss.backward()

    stats = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            g = param.grad
            stats[name] = {'norm': g.norm().item(), 'zero_pct': (g==0).double().mean().item()}

    norms = [s['norm'] for s in stats.values()]
    if min(norms) < 1e-7 or max(norms)/(min(norms)+1e-10) > 1000: print("⚠️ VANISHING")
    if not all(n <= 100 for n in norms): print("⚠️ EXPLODING or non-finite")  # NaN fails every comparison
    for name, s in stats.items():
        # many zero grads can mean dead ReLU units, masks, or sparse inputs; confirm with per-unit activations
        if s['zero_pct'] > 0.5: print(f"⚠️ >50% ZERO GRADS: {name}")
```

## LR Selection

```python
def lr_range_test(model, optimizer, train_loader, train_step, steps=100, start_lr=1e-7, end_lr=10):
    # train_step(batch) does one update with `optimizer` and returns the loss as a float
    assert len(optimizer.param_groups) == 1, "single param group only: the sweep sets one lr for the whole model"
    import copy
    saved = copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict())
    lr_mult = (end_lr / start_lr) ** (1 / steps)
    lr, losses = start_lr, []
    try:
        for _, batch in zip(range(steps), train_loader):
            optimizer.param_groups[0]['lr'] = lr
            losses.append((lr, train_step(batch)))
            lr *= lr_mult
            if losses[-1][1] > losses[0][1] * 4: break
    finally:
        model.load_state_dict(saved[0]); optimizer.load_state_dict(saved[1])  # restores weights and optimizer state even on error; NOT .grad buffers, train/eval mode, or RNG state
    return losses  # Optimal: steepest descent before explosion
```

## Batch Size Effects

- **Small**: Better generalization, noisy
- **Large**: Faster, sharp minima
- **Linear Scaling**: If batch×k, then LR×k (with warmup)

## Pre-Training Checks

```python
# 1. Overfit single batch
single_batch = next(iter(train_loader))
for _ in range(1000):
    loss = train_step(single_batch)
assert loss < 0.01

# 2. Check gradient flow
diagnose_gradients(model, train_loader, criterion)

# 3. Verify data
for x, y in train_loader:  # full pass: catches NaN and Inf in any batch
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
```

**Outcome**: ReLU/LeakyReLU, He init, batch norm, residuals, gradient clipping, warmup, monitoring

## Bundled Files

Open the one the task needs; paths are relative to this file.

- [loss-curve-interpretation](references/loss-curve-interpretation.md): what each curve shape means and what to try
- [gradient-pathologies-reference](references/gradient-pathologies-reference.md): vanishing, exploding and dead gradients, with causes and fixes
- PyTorch tools in `scripts/`: `diagnose_gradients.py`, `analyze_activations.py`, `compare_training_runs.py`; usage in [scripts/README](scripts/README.md)

## Checklist

- [ ] Run single-batch overfit test to verify model can memorize one batch (loss < 0.01)
- [ ] Check gradient norms across all layers for vanishing (<1e-7) or exploding (>100) patterns
- [ ] Verify activation statistics: flag layers with >50% zero activations (dead ReLU)
- [ ] Confirm no NaN or Inf values in training data before starting training
- [ ] Validate learning rate with LR range test (select steepest descent point before explosion)
- [ ] Ensure gradient clipping is enabled (`max_norm=1.0`) for models prone to gradient spikes
- [ ] Check train/val loss divergence: widening gap indicates overfitting, both high indicates underfitting
- [ ] Apply warmup schedule when using large batch sizes (linear scaling rule)
- [ ] Monitor loss curve for plateaus and apply cyclical LR or ReduceLROnPlateau as needed
