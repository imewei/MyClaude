# TLS certificates

Tested with cert-manager 1.22 CRDs and Vault 2.2.

## Pick the issuer and lifetime

- **Publicly trusted names**: ACME (Let's Encrypt or another CA), automated.
- **Internal names and mTLS**: a private CA (Vault PKI), lifetimes of hours to days. Every client must trust its root.

Maximum lifetime of publicly trusted certificates (CA/Browser Forum SC-081v3), by issue date:

| From | Maximum |
|------|---------|
| 15 Mar 2026 | 200 days |
| 15 Mar 2027 | 100 days |
| 15 Mar 2029 | 47 days |

Let's Encrypt is ahead of it: 90 days now, 64 from 10 Feb 2027, 45 from 16 Feb 2028, and no `clientAuth` usage, so it cannot issue mTLS client certificates. Manual renewal and hard-coded "renew 30 days before expiry" rules break under this; renew at a fraction of the lifetime (two thirds through) or follow ACME Renewal Information.

## cert-manager, public certificate

```yaml
apiVersion: cert-manager.io/v1
kind: ClusterIssuer
metadata:
  name: letsencrypt
spec:
  acme:
    server: https://acme-v02.api.letsencrypt.org/directory   # test against acme-staging-v02: production has rate limits
    email: certs@example.com
    privateKeySecretRef:
      name: letsencrypt-account
    solvers:
      - http01:
          ingress:
            ingressClassName: nginx
---
apiVersion: cert-manager.io/v1
kind: Certificate
metadata:
  name: www
  namespace: web
spec:
  secretName: www-tls
  dnsNames: [www.example.com]
  renewBeforePercentage: 33
  privateKey:
    algorithm: ECDSA
    size: 256
    rotationPolicy: Always    # default since 1.18
  issuerRef:
    name: letsencrypt
    kind: ClusterIssuer
```

HTTP-01 needs the name reachable on port 80; wildcards need a DNS-01 solver. Leave `duration` unset for ACME: the CA decides.

## cert-manager with Vault

The `path` is the role's `sign` endpoint. cert-manager logs in with a short ServiceAccount token, which needs permission to request it.

```yaml
apiVersion: v1
kind: ServiceAccount
metadata:
  name: vault-issuer
  namespace: web
---
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: vault-issuer
  namespace: web
rules:
  - apiGroups: [""]
    resources: [serviceaccounts/token]
    resourceNames: [vault-issuer]
    verbs: [create]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: vault-issuer
  namespace: web
subjects:
  - kind: ServiceAccount
    name: cert-manager
    namespace: cert-manager
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: Role
  name: vault-issuer
---
apiVersion: cert-manager.io/v1
kind: Issuer
metadata:
  name: vault-internal
  namespace: web
spec:
  vault:
    server: https://vault.internal.example.com:8200
    path: pki_int/sign/web
    caBundleSecretRef:          # CA of Vault's own HTTPS listener
      name: vault-server-ca
      key: ca.crt
    auth:
      kubernetes:
        mountPath: /v1/auth/kubernetes
        role: cert-manager-web
        serviceAccountRef:
          name: vault-issuer
---
apiVersion: cert-manager.io/v1
kind: Certificate
metadata:
  name: api
  namespace: web
spec:
  secretName: api-tls
  dnsNames: [api.internal.example.com]
  duration: 24h                 # default 90d; must fit the Vault role max_ttl
  renewBeforePercentage: 33
  usages: [digital signature, server auth]
  privateKey:
    algorithm: ECDSA
    size: 256
  issuerRef:
    name: vault-internal
    kind: Issuer
```

On the Vault side, with the Kubernetes auth method already configured, bind a role to that ServiceAccount and audience:

```bash
printf 'path "pki_int/sign/web" { capabilities = ["update"] }\n' | vault policy write pki-web -
vault write auth/kubernetes/role/cert-manager-web \
  bound_service_account_names=vault-issuer bound_service_account_namespaces=web \
  audience=vault://web/vault-internal token_policies=pki-web token_ttl=5m
```

## Vault PKI

Root and intermediate, a narrow role, then one certificate. In production keep the root offline and only import the signed intermediate.

```bash
set -euo pipefail
umask 077

vault secrets enable pki
vault secrets tune -max-lease-ttl=87600h pki        # default 768h silently shortens the CA to 32 days
vault write -field=certificate pki/root/generate/internal \
  common_name="Example Root CA" ttl=87600h > root.crt

vault secrets enable -path=pki_int pki
vault secrets tune -max-lease-ttl=43800h pki_int
vault write -field=csr pki_int/intermediate/generate/internal \
  common_name="Example Intermediate CA" > int.csr
vault write -field=certificate pki/root/sign-intermediate \
  csr=@int.csr ttl=43800h > int.crt
vault write pki_int/intermediate/set-signed certificate=@int.crt
vault write pki_int/config/urls \
  issuing_certificates="$VAULT_ADDR/v1/pki_int/ca" \
  crl_distribution_points="$VAULT_ADDR/v1/pki_int/crl"

vault write pki_int/roles/web \
  allowed_domains=internal.example.com allow_subdomains=true \
  allow_localhost=false client_flag=false require_cn=false \
  key_type=ec key_bits=256 ttl=24h max_ttl=72h

# Key generated on the host; only the CSR leaves it
openssl req -new -newkey ec -pkeyopt ec_paramgen_curve:P-256 -noenc \
  -keyout tls.key -out tls.csr -subj "/CN=api.internal.example.com" \
  -addext "subjectAltName=DNS:api.internal.example.com"
vault write -format=json pki_int/sign/web \
  csr=@tls.csr > signed.json    # names come from the CSR; a common_name= argument is ignored
jq -r '.data.certificate' signed.json > tls.crt
jq -r '.data.certificate, .data.issuing_ca' signed.json > fullchain.crt   # what the server presents

openssl verify -CAfile root.crt -untrusted int.crt tls.crt
openssl x509 -in tls.crt -noout -enddate -ext subjectAltName,extendedKeyUsage
```

Role defaults to override: `allow_localhost` and `client_flag` are on, and so is `require_cn`, which refuses the SAN-only request cert-manager sends for the `api` Certificate above. Use `sign` rather than `issue`, which generates the key in Vault and returns it in the response. Give the issuing client `update` on `pki_int/sign/web` only, never `pki_int/*`. Requests above `max_ttl` are capped, not refused, so read the expiry of what you got back.

## Reload without restart

A renewed file changes nothing until the process reloads it.

| Server | Reload |
|--------|--------|
| nginx | `nginx -t && nginx -s reload` |
| Vault Agent writing the files | `exec` block on the template (`command` is deprecated) |
| Kubernetes Secret volume | Updates in place (not with `subPath`); the app must still re-read it |
| App that cannot re-read | Rolling restart on Secret change |

In a Python server, swap in a whole new context. If `load_cert_chain` on the live one meets a mismatched pair (cert written, key not yet), it raises and every later handshake fails.

```python
import logging
import os
import ssl
import threading
import time


class ReloadingTLS:
    def __init__(self, cert: str, key: str) -> None:
        self.cert, self.key = cert, key
        self._current = self._load()
        self.context = self._load()           # give this one to the server
        self.context.sni_callback = self._select

    def _load(self) -> ssl.SSLContext:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(self.cert, self.key)
        return ctx

    def _select(self, sock: ssl.SSLObject | ssl.SSLSocket, name: str | None, ctx: ssl.SSLContext) -> None:
        sock.context = self._current          # runs on every handshake, with or without SNI

    def reload(self) -> bool:
        try:
            self._current = self._load()
        except (OSError, ssl.SSLError):
            logging.exception("certificate reload failed; keeping the previous one")
            return False
        return True

    def watch(self, interval: float = 60.0) -> None:
        def loop() -> None:
            seen = None
            while True:
                try:
                    stamp = os.stat(self.cert).st_mtime_ns
                    if stamp != seen and self.reload():
                        seen = stamp
                except OSError:
                    logging.exception("cannot stat certificate")
                time.sleep(interval)

        threading.Thread(target=loop, daemon=True).start()
```

Long-lived connections keep the old certificate until they reconnect; set a maximum connection age.

## Expiry monitoring

Watch both the issuer and what the endpoint actually serves; a renewed Secret with a server that never reloaded looks healthy to cert-manager.

```yaml
groups:
  - name: certificates
    rules:
      - alert: CertificateRenewalOverdue
        expr: time() - certmanager_certificate_renewal_timestamp_seconds > 3600
        for: 15m
      - alert: CertificateNotReady
        expr: certmanager_certificate_ready_status{condition="False"} == 1
        for: 15m
      - alert: ServedCertificateExpiring     # blackbox_exporter probe
        expr: probe_ssl_earliest_cert_expiry - time() < 6 * 3600
        for: 5m
```

Set the probe threshold below the normal renewal point of your shortest certificate (8 hours remaining for the 24h one above), and use a separate, longer threshold for public certificates. Monitor the CA certificates too; an expired intermediate takes everything down at once.

## Private keys

- Generate where used; never in git, images, CI logs or environment variables. Mode `0600`, owned by the service user.
- Kubernetes Secrets are only base64: restrict `get`/`list` on them and enable encryption at rest.
- A new key at each renewal (`rotationPolicy: Always`) limits what a leaked one is worth.
- On compromise, reissue and revoke (`vault write pki_int/revoke serial_number=...`), but assume many clients never check revocation: short lifetimes are the real control.
