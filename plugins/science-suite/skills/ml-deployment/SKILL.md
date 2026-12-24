---
name: ml-deployment
description: "Use when deploying or operating ML models: serving with FastAPI, TorchServe or Triton, quantization to INT8, pruning, ONNX or TensorRT export, production ML engineering (serialization, inference scaling, drift monitoring), MLOps pipelines (Airflow, Dagster) with automated training and retraining, Docker, Kubernetes or cloud infrastructure, or federated learning across data owners. To design or tune a model use deep-learning or machine-learning."
---

> **Loading a routing target.** `dev-suite:*`, `research-suite:*`, and `science-suite:*` sub-skill targets below (those not registered in `plugin.json`)
> are slash-only (`disable-model-invocation: true`) — the Skill tool will not fire them; registered hubs and workflow
> skills invoke normally. Load a sub-skill by reading its file with the Read tool at `${CLAUDE_PLUGIN_ROOT}/skills/<name>/SKILL.md` (Claude Code substitutes that variable with this plugin's install directory). A target in a sibling suite cannot be
> read by path (installs live in separate directories); reach it by invoking that suite's hub. Targets from other plugins (`superpowers:*`,
> `ecc:*`, …) are unaffected and invoke normally.

**Read the sub-skill the tree selects before looking for inputs or answering.** This hub routes; the method, and which inputs it needs, are in the sub-skill.

# ML Deployment

Orchestrator for ML model deployment and MLOps. Routes problems to the appropriate specialized skill.

## Expert Agent

- **`ml-expert`**: Specialist for ML deployment, serving infrastructure, and production ML operations.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/ml-expert.md`
  - *Capabilities*: Model serving, optimization for inference, CI/CD for ML, monitoring, and federated learning.

## Core Skills

### [Model Deployment Serving](../model-deployment-serving/SKILL.md)
Serving infrastructure: FastAPI, TorchServe, Triton, BentoML, and REST/gRPC endpoints.

### [Model Optimization Deployment](../model-optimization-deployment/SKILL.md)
Post-training inference optimization: quantization, pruning, ONNX export, TensorRT, and mobile deployment. For training-time scaling (distributed training, mixed precision), see the `deep-learning` hub.

### [ML Engineering Production](../ml-engineering-production/SKILL.md)
Production ML engineering: type-safe code, testing, data pipelines, monitoring, and drift detection for maintainable ML systems.

### [ML Pipeline Workflow](../ml-pipeline-workflow/SKILL.md)
End-to-end ML pipelines: Airflow, Prefect, Metaflow, and automated retraining workflows.

### [DevOps ML Infrastructure](../devops-ml-infrastructure/SKILL.md)
ML infrastructure: Docker, Kubernetes, GPU provisioning, and cloud ML platforms (AWS/GCP/Azure).

### [Federated Learning](../federated-learning/SKILL.md)
Privacy-preserving ML: federated averaging (Flower) and differential privacy (Opacus).

## Routing Decision Tree

```
What is the ML deployment task?
|
+-- Expose a model via an API endpoint?
|   --> science-suite:model-deployment-serving
|
+-- Reduce model size / latency for inference?
|   --> science-suite:model-optimization-deployment
|
+-- Model serialization, inference scaling / high-performance inference, production ML code quality / monitoring / drift?
|   --> science-suite:ml-engineering-production
|
+-- Automate training / retraining pipelines, or make one reproducible?
|   --> science-suite:ml-pipeline-workflow
|
+-- Container / Kubernetes / cloud infrastructure?
|   --> science-suite:devops-ml-infrastructure
|
+-- Federated / privacy-preserving training across separate data owners?
|   --> science-suite:federated-learning
|   (shared-data DDP/FSDP distributed training: deep-learning)
|
+-- None of the above / concern is ambiguous?
    --> Delegate to ml-expert for open-ended triage, or clarify the
        primary concern and re-enter the routing decision tree.
```

## Skill Selection Table

| Task | Skill |
|------|-------|
| REST/gRPC serving, Triton | `science-suite:model-deployment-serving` |
| Quantization, ONNX, TensorRT | `science-suite:model-optimization-deployment` |
| Serialization, ML code quality, drift, monitoring | `science-suite:ml-engineering-production` |
| Airflow, Prefect, retraining | `science-suite:ml-pipeline-workflow` |
| Docker, K8s, GPU cloud | `science-suite:devops-ml-infrastructure` |
| FedAvg, differential privacy | `science-suite:federated-learning` |

## Checklist

- [ ] Validate model accuracy after optimization (quantization/pruning) matches baseline
- [ ] Load-test serving endpoint before production release
- [ ] Implement model versioning and rollback capability in serving layer
- [ ] Set up data drift and prediction drift monitoring post-deployment
- [ ] Use containerized environments to ensure dev/prod parity
- [ ] Define SLOs (latency p99, throughput) before choosing serving stack
- [ ] Automate retraining trigger conditions in pipeline workflow
- [ ] Audit federated learning implementations for privacy guarantees before use
