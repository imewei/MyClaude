---
name: devops-ml-infrastructure
disable-model-invocation: true
description: DevOps for ML with GitHub Actions pipelines, Terraform IaC, Docker/Kubernetes, and cloud ML platforms (SageMaker, Azure ML, Vertex AI). Use when automating training, deploying models, or provisioning ML infrastructure.
---

# DevOps and ML Infrastructure

ML-specific infrastructure patterns for training, deployment, and experiment tracking.

## Expert Agent

- **`ml-expert`**: Unified specialist for MLOps and Infrastructure.
  - *Location*: `${CLAUDE_PLUGIN_ROOT}/agents/ml-expert.md`

For general CI/CD, Terraform IaC, and Kubernetes patterns, see `dev-suite` skills.

## ML Platform Selection

| Platform | Use Case |
|----------|----------|
| SageMaker | AWS-native training & serving |
| Vertex AI | GCP-native ML pipelines |
| MLflow | Experiment tracking & registry |
| W&B | Experiment dashboards |

## Cloud ML Platforms

Caution: `Model.upload` and the `deploy` calls below create cloud resources (endpoints are billable); run them only on an explicit user request for deployment.

### AWS SageMaker
```python
from sagemaker.pytorch import PyTorchModel  # needs sagemaker<3; 3.x removed this module
model = PyTorchModel(model_data="s3://bucket/model.tar.gz", role=role, entry_point="inference.py",
                     framework_version="2.3.0", py_version="py311")  # a pair listed by your SDK version
predictor = model.deploy(instance_count=2, instance_type="ml.m5.xlarge")  # billable
```

### GCP Vertex AI
```python
from google.cloud import aiplatform
model = aiplatform.Model.upload(
    display_name="my-model", artifact_uri="gs://bucket/model/",
    serving_container_image_uri="<serving-container-image-uri>")  # placeholder: prebuilt or custom image
endpoint = model.deploy(machine_type="n1-standard-4")  # billable
```

## Experiment Tracking

```python
import mlflow

mlflow.set_experiment("model-v2")
with mlflow.start_run():
    mlflow.log_params({"lr": 0.001, "epochs": 50})
    mlflow.log_metrics({"accuracy": 0.92, "loss": 0.08})
    mlflow.pytorch.log_model(model, "model")
```

## Training Pipeline Pattern

```python
# Data validation → Train → Evaluate → Register → Deploy
# Scripts and configs below are user-provided placeholders for your project, not files shipped here
stages = {
    "validate": "python scripts/validate_data.py --schema configs/schema.yaml",
    "train":    "python scripts/train.py --config configs/model.yaml",
    "evaluate": "python scripts/evaluate.py --min-accuracy 0.85",
    "register": "python scripts/register_model.py --registry mlflow",
}
```

## Inference Optimization

| Technique | Impact |
|-----------|--------|
| Batching | Throughput: 5-10x |
| torch.compile | Latency: 2-3x |
| Quantization | Memory: 2-4x reduction |
| Connection pooling | Concurrency improvement |

## ML Best Practices

| Area | Practice |
|------|----------|
| **Data** | Validate schema, detect drift, version datasets |
| **Training** | Performance gates, reproducible seeds, checkpointing |
| **Serving** | Health probes, canary deploys, automated rollback |
| **Tracking** | Log all hyperparams, metrics, and artifacts |

## Checklist

- [ ] Verify experiment tracking logs all hyperparameters, metrics, and model artifacts
- [ ] Confirm training pipeline includes data validation stage with schema checks
- [ ] Ensure model registry stores versioned artifacts with promotion stages (staging, production)
- [ ] Check that inference endpoints have health probes and readiness checks configured
- [ ] Validate canary deployment rollback triggers on accuracy degradation thresholds
- [ ] Confirm reproducible seeds are set in training scripts and logged to experiment tracker
- [ ] Ensure Docker images pin dependency versions and use multi-stage builds
- [ ] Verify GPU resource requests match actual training requirements to avoid over-provisioning
- [ ] Check that data drift detection is active on serving endpoints
