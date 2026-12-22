---
name: model-optimization-deployment
disable-model-invocation: true
description: Neural network optimization techniques including quantization (INT8/FP16) and framework conversion (ONNX, TFLite, TensorRT), with pruning and distillation compared at overview level. Use when compressing models for edge/mobile deployment or maximizing inference throughput. For serving infrastructure setup (APIs, Docker, K8s, cloud), see model-deployment-serving.
---

# Model Optimization & Deployment

> **Precision.** A model of a scientific quantity (PINN, neural ODE, surrogate of a simulation or force field) runs in float64, complex128 and int64. Reduced precision (float32, float16, bfloat16, TF32, int8) is for general ML engineering, and for a scientific model only when the user has explicitly authorized it for a named component, with a float64 reference comparison and a disclosed error.

## Expert Agent

For neural network optimization (quantization, pruning, distillation) and production serving, delegate to:

- **`neural-network-master`**: Deep learning architectures, model compression, and deployment.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/neural-network-master.md`

Optimize neural networks and deploy to production environments.

---

## Optimization Techniques

| Technique | Size Reduction | Speed Increase | Accuracy Impact |
|-----------|----------------|----------------|-----------------|
| INT8 Quantization | 4x | 2-4x | Small (<1%) |
| Pruning (90% sparse) | 1x as dense tensors (up to ~10x only with sparse storage or compression) | Varies | Small-Medium |
| Knowledge Distillation | Custom | Custom | Small |
| FP16 Mixed Precision | 2x | 1.5-2x | Minimal |

---

## Quantization

```python
import torch

# Post-Training Dynamic Quantization
model_int8 = torch.quantization.quantize_dynamic(
    model_fp32, {torch.nn.Linear}, dtype=torch.qint8
)
# Result: 4x smaller, 2-4x faster on CPU
```

| Type | When to Use |
|------|-------------|
| Post-training dynamic | Quick deployment, NLP models |
| Post-training static | Vision models, calibration dataset available |
| Quantization-aware training | Maximum accuracy preservation |

---

## Framework Conversion

| Source | Target | Command/Method |
|--------|--------|----------------|
| PyTorch | ONNX | `torch.onnx.export(model, input, "model.onnx")` |
| TensorFlow | TFLite | `tf.lite.TFLiteConverter.from_saved_model()` |
| ONNX | TensorRT | `trtexec --onnx=model.onnx` |
| PyTorch | TorchScript | `torch.jit.trace(model, input)` |

---

## Serving Frameworks

| Framework | Best For | Key Features |
|-----------|----------|--------------|
| TorchServe | PyTorch models | REST API, batching, versioning |
| TF Serving | TensorFlow models | gRPC/REST, high performance |
| Triton | Multi-framework | Dynamic batching, GPU optimization |
| ONNX Runtime | Cross-platform | CPU/GPU, edge deployment |

---

## Hardware Optimization

| Target | Optimization |
|--------|--------------|
| NVIDIA GPU | TensorRT, mixed precision, batch ops |
| CPU | ONNX Runtime, INT8 quantization |
| Mobile | TFLite, Core ML, quantization |
| TPU | XLA compilation, large batches |

---

## Best Practices

| Practice | Implementation |
|----------|----------------|
| Benchmark first | Profile latency before optimizing |
| Validate accuracy | Test after each optimization step |
| Start simple | Try quantization before pruning |
| Match hardware | Optimize for deployment target |
| Version models | Track optimized model lineage |
| Monitor production | Track latency, throughput, errors |

---

## Common Pitfalls

| Pitfall | Solution |
|---------|----------|
| Over-optimization | Stop when accuracy drops unacceptably |
| Wrong target | Profile actual deployment hardware |
| Ignoring batch size | Tune batch size for throughput vs latency |
| No rollback plan | Keep original model, version everything |
| Missing monitoring | Add latency/error rate tracking |

---

## Deployment Checklist

**Pre-Deployment:**
- [ ] Model optimized (quantization/pruning)
- [ ] Exported to deployment format
- [ ] Benchmarked on target hardware
- [ ] Accuracy validated after optimization

**Deployment:**
- [ ] Serving infrastructure configured
- [ ] Autoscaling enabled
- [ ] Monitoring active (latency, throughput)
- [ ] A/B testing capability ready

**Post-Deployment:**
- [ ] Production metrics monitored
- [ ] Alerting configured
- [ ] Rollback mechanism tested
- [ ] Model update pipeline ready

---

**Version**: 1.0.5
