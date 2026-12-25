# Azure Key Vault

Python signatures checked against `azure-identity` 1.27 and `azure-keyvault-secrets` 4.12; CLI flags against Azure CLI 2.94. The calls were not run against a live vault.

Use it for workloads in Azure that can authenticate with a managed identity or federation. For short-lived database credentials issued per request, use Vault instead.

## Access model

Use **Azure RBAC**. Vaults created through control-plane API `2026-02-01` or later default to it; existing vaults keep whatever they had, and a template on an older API version may still create access-policy vaults, so set it explicitly. Access policies remain supported but anyone with `Contributor` on the vault can write themselves a policy and read every secret.

Under RBAC, even a subscription Owner has no data access until assigned a data role: `Key Vault Secrets User` to read, `Key Vault Secrets Officer` to write. One vault per application per environment keeps the scope simple.

```bash
az keyvault create --name kv-web-prod --resource-group rg-web \
  --enable-rbac-authorization true --enable-purge-protection true --retention-days 90
vault_id=$(az keyvault show --name kv-web-prod --query id --output tsv)

az identity create --name id-web --resource-group rg-web
principal=$(az identity show --name id-web --resource-group rg-web --query principalId --output tsv)
az role assignment create --assignee-object-id "$principal" --assignee-principal-type ServicePrincipal \
  --role "Key Vault Secrets User" --scope "$vault_id"
```

Attach the identity to the compute (App Service, VM, Container Apps) or, on AKS, federate it with a ServiceAccount (workload identity). Role assignments take minutes to apply.

## Python

`DefaultAzureCredential` tries many sources in turn, so a misconfigured server can silently authenticate as something else. Pin the choice with `AZURE_TOKEN_CREDENTIALS`: `ManagedIdentityCredential` in Azure (covers AKS workload identity), `AzureCliCredential` on a laptop. `require_envvar=True` makes a missing setting fail at startup. Set `AZURE_CLIENT_ID` for a user-assigned identity.

```python
import os
import time
from datetime import UTC, datetime, timedelta

from azure.identity import DefaultAzureCredential
from azure.keyvault.secrets import SecretClient


def make_client() -> SecretClient:
    credential = DefaultAzureCredential(require_envvar=True)
    return SecretClient(vault_url=os.environ["KEY_VAULT_URL"], credential=credential)


class CachedSecret:
    """Read through a short cache: per-request reads hit the vault's throttling limits."""

    def __init__(self, client: SecretClient, name: str, ttl: float = 300.0) -> None:
        self._client, self._name, self._ttl = client, name, ttl
        self._value: str | None = None
        self._read_at = 0.0

    def get(self, *, refresh: bool = False) -> str:
        """Pass refresh=True after an authentication failure: the secret may have rotated."""
        if refresh or self._value is None or time.monotonic() - self._read_at > self._ttl:
            value = self._client.get_secret(self._name).value  # no version: latest
            if value is None:
                raise RuntimeError(f"secret {self._name!r} has no value")
            self._value, self._read_at = value, time.monotonic()
        return self._value


def store_new_version(client: SecretClient, name: str, value: str, days: int = 90) -> str:
    secret = client.set_secret(
        name,
        value,
        content_type="password",
        expires_on=datetime.now(UTC) + timedelta(days=days),
    )
    return secret.properties.version or ""


def disable_old_versions(client: SecretClient, name: str, keep: str) -> None:
    """Call only after every consumer has picked up the new version."""
    for props in client.list_properties_of_secret_versions(name):
        if props.version != keep and props.enabled:
            client.update_secret_properties(name, props.version, enabled=False)
```

Never log the value or the credential chain at DEBUG.

## GitHub Actions through OIDC

No client secret. Create a second identity for deployment, grant it only what it needs, and federate it with one repository environment:

```bash
az identity federated-credential create --name gh-production --identity-name id-deploy \
  --resource-group rg-web --issuer https://token.actions.githubusercontent.com \
  --subject "repo:example-org/web:environment:production" \
  --audiences api://AzureADTokenExchange
```

The subject must match the token exactly. Repositories created, renamed or transferred since 15 July 2026 send `repo:<org>@<org_id>/<repo>@<repo_id>:environment:production`; a mismatch fails at login with "No matching federated identity record found".

```yaml
name: deploy
on:
  push:
    branches: [main]
permissions:
  id-token: write
  contents: read
jobs:
  deploy:
    runs-on: ubuntu-latest
    environment: production
    steps:
      - uses: actions/checkout@v7
      - uses: azure/login@v3
        with:
          client-id: ${{ vars.AZURE_CLIENT_ID }}
          tenant-id: ${{ vars.AZURE_TENANT_ID }}
          subscription-id: ${{ vars.AZURE_SUBSCRIPTION_ID }}
      - name: Deploy with the secret
        run: |
          DB_PASSWORD=$(az keyvault secret show --vault-name kv-web-prod --name db-password --query value --output tsv)
          echo "::add-mask::$DB_PASSWORD"
          export DB_PASSWORD
          ./deploy.sh
```

Keep the value in the one step that needs it; `GITHUB_ENV` exposes it to every later step. `add-mask` covers one line, so mask each line of a multi-line secret or write it straight to a file.

## Deletion protection

Soft delete is always on (7 to 90 days, default 90, fixed at vault creation). A deleted name cannot be reused until recovered or purged, so `set_secret` on it conflicts. Purge protection, which cannot be turned off, blocks purging during retention: enable it in production, leave it off in throwaway test vaults that must reuse names.

```bash
az keyvault secret list-deleted --vault-name kv-web-prod --query "[].name"
az keyvault secret recover --vault-name kv-web-prod --name db-password
```

## Rotation

Key Vault does not rotate secrets by itself (keys have rotation policies, certificates auto-renew). Set `expires_on`, subscribe to the Event Grid `SecretNearExpiry` event (30 days before expiry) and have a Function write the new version. For zero downtime keep two valid credentials and alternate them.

`expires_on` is informational: an expired secret can still be read. `enabled=False` is what blocks it.

## When access fails

| Symptom | Look for |
|---------|----------|
| 403 on an RBAC vault | Missing data role, wrong identity, or assignment not yet propagated |
| 403 `AccessDenied` on an access-policy vault | No policy for this identity |
| 403 `ForbiddenByFirewall` | Vault network rules |
| 429 | Reading per request; cache |

Send vault diagnostic logs (`AuditEvent`) to Log Analytics to see who read what.
