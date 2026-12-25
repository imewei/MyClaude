# <AlertName>: <service>

Owner: <team> | Severity: <level> | Last exercised: <YYYY-MM-DD> | Dashboard: <URL>

## Symptom

Alert `<AlertName>` fires when `<expression>` holds for <duration>. What people see: <errors, latency, missing data>.

## Impact

<Who is affected, what stops working, what still works, which SLO is burning. When this becomes urgent.>

## Before you start

Needs <cluster or host access, roles>. Set these once; the commands below use them.

```bash
export NS=CHANGE_ME                 # namespace
export SVC=CHANGE_ME                # deployment name, also the `app` label and Prometheus `job`
export PROM=http://localhost:9090   # Prometheus base URL
```

## Checks

Run in order. Stop at the first that matches and go to its mitigation.

1. Did a deploy cause it? A rollout time close to the alert start points to mitigation A.

   ```bash
   kubectl -n "$NS" rollout history deploy/"$SVC"
   kubectl -n "$NS" get rs -l app="$SVC" --sort-by=.metadata.creationTimestamp
   ```

2. Are pods healthy? Restarts, `OOMKilled` or not-ready pods point to mitigation B.

   ```bash
   kubectl -n "$NS" get pods -l app="$SVC" -o wide
   kubectl -n "$NS" events --types=Warning
   ```

3. What is failing? Note the dominant error and the dependency it names; a failing dependency points to mitigation C.

   ```bash
   kubectl -n "$NS" logs -l app="$SVC" --since=15m --tail=200 --prefix | grep -iE 'error|exception|timeout'
   curl -fsSG "$PROM/api/v1/query" --data-urlencode \
     "query=sum by (code) (rate(http_requests_total{job=\"$SVC\"}[5m]))"
   ```

## Mitigation

Restore service first; find the cause afterwards. Before restarting anything, save the evidence: `kubectl -n "$NS" logs <pod> --previous > <pod>.log`.

### A. Roll back

```bash
kubectl -n "$NS" rollout undo deploy/"$SVC"
kubectl -n "$NS" rollout status deploy/"$SVC" --timeout=5m
```

If a GitOps controller manages the deployment, it reverts this: revert the commit instead. Do not roll back past a schema migration that the old version cannot read. Undo: redeploy the newer version.

### B. Add capacity

```bash
kubectl -n "$NS" get hpa                 # an autoscaler overrides a manual replica count
kubectl -n "$NS" scale deploy/"$SVC" --replicas=CHANGE_ME
```

Undo: scale back to the previous count.

### C. Dependency failure

<Feature flag or setting that degrades gracefully, how to set it, how to unset it.>

## Escalation

Escalate to <role, paging target> if no mitigation works within <minutes>, data may be lost or exposed, or <other condition>. Send: alert link, start time, checks run with output, actions taken.

## Verification

The alert resolving is not enough on its own. Confirm that for <duration>:

```bash
kubectl -n "$NS" rollout status deploy/"$SVC" --timeout=5m
curl -fsSG "$PROM/api/v1/query" --data-urlencode \
  "query=sum(rate(http_requests_total{job=\"$SVC\",code=~\"5..\"}[5m])) / sum(rate(http_requests_total{job=\"$SVC\"}[5m]))"
```

Expected: error ratio below <threshold>. An empty result means no 5xx series or no traffic: check the request rate before calling it healthy.

## Follow-up

<Incident record, cause analysis, what to change in this runbook and the alert.>
