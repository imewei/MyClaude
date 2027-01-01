---
name: cloud-provider-patterns
disable-model-invocation: true
description: Design cloud-native architectures with a cross-cloud service comparison (AWS/GCP/Azure), AWS Lambda serverless patterns, Terraform IaC, IAM least privilege, and cost optimization. Use when provisioning cloud resources, designing Lambda functions, or writing Terraform configurations.
---

# Cloud Provider Patterns

## Expert Agent

No dev-suite agent specializes in cloud architecture directly. For general cloud/IaC and
Kubernetes patterns, defer to `ecc:kubernetes-patterns` (external ECC plugin, if installed); `software-architect` can review
cross-cutting infrastructure design for scientific-computing workloads.


## Service Comparison

| Capability | AWS | GCP | Azure |
|------------|-----|-----|-------|
| Compute (serverless) | Lambda | Cloud Functions | Azure Functions |
| Container orchestration | EKS / Fargate | GKE / Cloud Run | AKS / Container Apps |
| Object storage | S3 | Cloud Storage | Blob Storage |
| Relational DB | RDS / Aurora | Cloud SQL / AlloyDB | Azure SQL / Azure Database for PostgreSQL |
| NoSQL | DynamoDB | Firestore / Bigtable | Cosmos DB |
| Message queue | SQS / SNS | Pub/Sub | Service Bus |
| Cache | ElastiCache | Memorystore | Azure Managed Redis |
| CDN | CloudFront | Cloud CDN | Azure Front Door |
| IaC native | CloudFormation | Infrastructure Manager (Terraform) | ARM / Bicep |


## Serverless Patterns

### AWS Lambda (Python)

```python
import json
import logging

logger = logging.getLogger()
logger.setLevel(logging.INFO)

def handler(event, context):
    """Process API Gateway event."""
    try:
        body = json.loads(event.get("body") or "{}")
        result = process_request(body)
        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(result),
        }
    except ValueError as exc:
        logger.warning("Validation error: %s", exc)
        return {"statusCode": 400, "body": json.dumps({"error": str(exc)})}
    except Exception as exc:
        logger.error("Unhandled error: %s", exc, exc_info=True)
        return {"statusCode": 500, "body": json.dumps({"error": "Internal error"})}

def process_request(body: dict) -> dict:
    return {"message": "processed", "input": body}
```

### Serverless Design Rules

- Keep functions small and single-purpose
- Externalize state to managed services (DynamoDB, S3)
- Set memory/timeout based on profiling, not guessing
- Use provisioned concurrency for latency-sensitive paths
- Implement idempotency for retried invocations


## Infrastructure as Code (Terraform)

### Module Structure

```text
infra/
  main.tf
  variables.tf
  outputs.tf
  providers.tf
  modules/
    networking/
    compute/
    database/
    monitoring/
```

### VPC + Lambda Example

```hcl
resource "aws_vpc" "main" {
  cidr_block           = var.vpc_cidr
  enable_dns_hostnames = true
  tags = { Name = "${var.project}-vpc" }
}

resource "aws_lambda_function" "api" {
  function_name = "${var.project}-api"
  runtime       = "python3.12"
  handler       = "handler.handler"
  filename      = data.archive_file.lambda_zip.output_path
  source_code_hash = data.archive_file.lambda_zip.output_base64sha256  # redeploy when contents change
  role          = aws_iam_role.lambda_exec.arn
  memory_size   = 256
  timeout       = 30

  environment {
    variables = {
      TABLE_NAME = aws_dynamodb_table.main.name
    }
  }

  vpc_config {
    subnet_ids         = aws_subnet.private[*].id
    security_group_ids = [aws_security_group.lambda.id]
  }
}
```

### Terraform Best Practices

- [ ] Use remote state (S3 with `use_lockfile = true`)
- [ ] Pin provider versions
- [ ] Use modules for reusable components
- [ ] Tag all resources with project, environment, owner
- [ ] Use `terraform plan` in CI before apply
- [ ] Store secrets in Vault or AWS Secrets Manager, not in tfvars


## IAM Patterns

### Least Privilege Template

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "dynamodb:GetItem",
        "dynamodb:PutItem",
        "dynamodb:Query"
      ],
      "Resource": "arn:aws:dynamodb:*:*:table/my-table"
    }
  ]
}
```

## Cost Optimization

| Strategy | Savings | Effort |
|----------|---------|--------|
| Right-size instances | 20-40% | Low |
| Reserved/Savings Plans | 30-60% | Medium |
| Spot/Preemptible instances | 60-90% | Medium |
| Auto-scaling | Variable | Medium |
| S3 lifecycle policies | 30-50% on storage | Low |
| Delete unused resources | Immediate | Low |

### Cost Monitoring

- Enable billing alerts at 50%, 80%, 100% of budget
- Use AWS Cost Explorer / GCP Billing / Azure Cost Management
- Tag resources for per-team cost allocation
- Review monthly for unused or oversized resources


## Architecture Checklist

- [ ] Services selected based on workload fit, not habit
- [ ] IaC manages all infrastructure (no manual console changes)
- [ ] IAM follows least privilege
- [ ] Multi-AZ or multi-region for critical services
- [ ] Cost alerts and tagging in place
- [ ] Secrets stored in managed secret service
- [ ] Backup and disaster recovery plan documented
