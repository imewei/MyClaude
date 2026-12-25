---
name: secrets-management
disable-model-invocation: true
description: Implement secrets management with HashiCorp Vault, AWS Secrets Manager, Azure Key Vault, or platform-native solutions with encryption, rotation, and access control. Use when storing API keys, database passwords, TLS certificates, or implementing secret rotation.
---

# Secrets Management

## Expert Agent

No dev-suite agent specializes in secrets management directly. For general secrets/credential
handling guidance, defer to `ecc:security-review` (only if the ecc plugin is installed); `quality-specialist` covers security-audit
concerns for scientific-computing codebases.

Secure credential storage with rotation and access control.

- [azure-key-vault.md](references/azure-key-vault.md): read when storing or reading secrets in Azure Key Vault (access model, Python, GitHub OIDC, rotation).
- [tls-certificates.md](references/tls-certificates.md): read when issuing, renewing, reloading or monitoring TLS certificates (cert-manager, Vault PKI).

---

## Tool Selection

| Tool | Best For | Features |
|------|----------|----------|
| HashiCorp Vault | Multi-cloud, dynamic secrets | Rotation, audit, fine-grained access |
| AWS Secrets Manager | AWS-native | RDS integration, auto-rotation |
| Azure Key Vault | Azure-native | RBAC; HSM-protected keys in the Premium tier |
| GitHub Secrets | GitHub Actions | Environment scopes |
| GitLab CI Variables | GitLab CI | Masked, protected |

---

## HashiCorp Vault

### GitHub Actions Integration

```yaml
# the job needs `permissions: id-token: write`; no long-lived VAULT_TOKEN to store or leak
- name: Import Secrets from Vault
  uses: hashicorp/vault-action@v4
  with:
    url: https://vault.example.com:8200
    method: jwt          # Vault JWT auth, bound to this repository and branch
    role: my-app-ci
    secrets: |
      secret/data/database username | DB_USERNAME ;
      secret/data/database password | DB_PASSWORD

- run: echo "Connecting as $DB_USERNAME"
```

### CLI Usage

```bash
printf %s "$DB_PASSWORD" | vault kv put secret/database username=admin password=-  # stdin keeps it out of shell history
vault kv get -field=password secret/database
```

---

## AWS Secrets Manager

### GitHub Actions

```yaml
- uses: aws-actions/configure-aws-credentials@v6  # OIDC: the job needs permissions id-token: write
  with:
    role-to-assume: arn:aws:iam::123456789012:role/github-deploy
    aws-region: us-east-1

- name: Get secret
  run: |
    SECRET=$(aws secretsmanager get-secret-value \
      --secret-id production/database \
      --query SecretString --output text | jq -r .password)
    echo "::add-mask::$SECRET"
    echo "DB_PASSWORD=$SECRET" >> $GITHUB_ENV
```

### Terraform

```hcl
resource "aws_db_instance" "main" {
  manage_master_user_password = true  # RDS keeps it in Secrets Manager; `password` would be stored in plain text in state
}
```

---

## Platform-Native Secrets

### GitHub Secrets

```yaml
# Pass secrets through scoped env vars; never echo them or interpolate ${{ secrets.* }} into shell source
- run: ./deploy.sh  # placeholder for your own script; it reads the variables below
  env:
    API_KEY: ${{ secrets.API_KEY }}
    DATABASE_URL: ${{ secrets.DATABASE_URL }}

# Environment-specific
deploy:
  environment: production
  steps:
    - run: ./deploy.sh
      env:
        API_KEY: ${{ secrets.PROD_API_KEY }}
```

### GitLab CI Variables

```yaml
deploy:
  script:
    - ./deploy.sh  # reads $API_KEY from the environment; never echo it
  # Variables: Protected (protected branches only), Masked (hidden in logs)
```

---

## External Secrets Operator (K8s)

```yaml
apiVersion: external-secrets.io/v1
kind: ExternalSecret
metadata:
  name: database-credentials
spec:
  refreshInterval: 1h
  secretStoreRef:
    name: vault-backend
  target:
    name: database-credentials
  data:
  - secretKey: password
    remoteRef:
      key: database/config
      property: password
```

---

## Secret Rotation

### Automated (AWS Lambda)

```python
def lambda_handler(event, context):
    client = boto3.client('secretsmanager')
    new_password = generate_strong_password()
    # Simplified: a failure between these two calls leaves the database and the secret out of step.
    # For real rotations use the Secrets Manager rotation template (createSecret, setSecret, testSecret,
    # finishSecret, keyed on ClientRequestToken), which stages AWSPENDING and is safe to retry.
    update_database_password(new_password)
    client.put_secret_value(
        SecretId='my-secret',
        SecretString=json.dumps({'password': new_password})
    )
```

### Manual Process

1. Generate new secret
2. Update in secret store
3. Deploy applications
4. Verify functionality
5. Revoke old secret

---

## Secret Scanning

### Pre-commit Hook

```bash
#!/bin/bash
docker run --rm -v "$(pwd):/repo" \
  trufflesecurity/trufflehog filesystem /repo --fail  # --fail: exit nonzero (183) when findings exist

if [ $? -ne 0 ]; then
  echo "Secret detected! Commit blocked."
  exit 1
fi
```

### CI Pipeline

```yaml
secret-scan:
  image:
    name: trufflesecurity/trufflehog:3.101.0
    entrypoint: [""]  # the image's own entrypoint would swallow the script
  script: trufflehog filesystem . --fail
  allow_failure: false
```

---

## Best Practices

| Practice | Implementation |
|----------|----------------|
| Never commit secrets | Use .gitignore, scanning |
| Environment separation | Different secrets per env |
| Rotate regularly | Automate rotation |
| Least privilege | Minimal access per service |
| Audit logging | Track secret access |
| Mask in logs | Use ::add-mask:: |

---

## Parallel Secret Operations

| Task | Implementation | Benefit |
|------|----------------|---------|
| **Rotation** | Lambda Fan-out | Rotate DB, API, and Service keys concurrently |
| **Fetching** | Async Client | Retrieve multiple secrets at startup |
| **Scanning** | Parallel File Walk | Faster trufflehog/gitleaks execution |
| **Replication** | Multi-region Async | Sync secrets across geographies |

---

## Common Pitfalls

| Pitfall | Solution |
|---------|----------|
| Secrets in code | Use secret stores |
| Same secret everywhere | Per-environment secrets |
| No rotation | Automate rotation |
| Overly broad access | Apply least privilege |
| Secrets in logs | Mask all sensitive values |

---

## Checklist

- [ ] Central secret store selected
- [ ] Secrets not committed to Git
- [ ] Environment-specific secrets
- [ ] Rotation policy defined
- [ ] Secret scanning in CI
- [ ] Audit logging enabled
- [ ] Least-privilege access

---

**Version**: 1.0.5
