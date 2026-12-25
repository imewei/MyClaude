# Runners

## Registration (changed; older instructions fail)

Create the runner first, then register the machine with the runner authentication token (`glrt-` prefix) it returns. Registration tokens have been disabled by default since GitLab 17.0 (`410 Gone - runner registration disallowed`) and are planned for removal in 20.0.

Create in the UI (project or group: Settings > CI/CD > Runners) or through the API with a token that has `create_runner` scope:

```bash
curl --fail --request POST "https://gitlab.example.com/api/v4/user/runners" \
  --header "PRIVATE-TOKEN: $GITLAB_TOKEN" \
  --data runner_type=project_type --data project_id=123 \
  --data tag_list=deploy --data run_untagged=false \
  --data access_level=ref_protected --data locked=true
```

```bash
gitlab-runner register --non-interactive \
  --url https://gitlab.example.com \
  --token "$RUNNER_AUTHENTICATION_TOKEN" \
  --executor docker \
  --docker-image alpine:3.22
```

Tags, protected, locked, run-untagged and timeout belong to the server-side runner now; `register` rejects `--tag-list`, `--locked`, `--access-level` and `--run-untagged=true` with a `glrt-` token, but accepts `--run-untagged=false` and silently ignores it (tested with runner 19.7). The Helm chart takes `runnerToken`, not `runnerRegistrationToken`.

## Executor

| Executor | Use when | Cost |
|----------|----------|------|
| Docker | Default on a VM you own | Containers share the host kernel |
| Kubernetes | You already run a cluster; one pod per job | Cluster to secure; no host Docker |
| Docker Autoscaler, Instance | Elastic cloud VMs, one job per VM for isolation | Cloud scale set plus a runner manager |
| Shell, SSH, VirtualBox, Parallels, Custom | Legacy or hardware access | Maintenance mode; shell jobs read each other's files |
| Docker Machine | Do not start new use | Deprecated, removal in GitLab 20.0 |

## Tags and protected runners

- A job runs only on a runner that has **all** the job's tags. `run_untagged` defaults to `true` even when tags are set, so a special-purpose runner picks up ordinary jobs unless you turn it off.
- A protected (`ref_protected`) runner runs only protected branches and tags. Put deploy credentials and privileged mode on such runners, so a feature branch cannot reach them.
- Job stuck in pending: check tags, protected versus branch, paused, and whether the runner is online.

## config.toml

```toml
concurrent = 4          # global; a freshly registered runner has 1, so jobs queue
check_interval = 3

[[runners]]
  name = "docker-general"
  url = "https://gitlab.example.com"
  token = "glrt-REPLACE_ME"      # secret; keep config.toml mode 0600
  executor = "docker"
  [runners.docker]
    image = "alpine:3.22"
    privileged = false
    volumes = ["/cache"]         # never /var/run/docker.sock
    allowed_images = ["registry.example.com/**", "alpine:*", "node:*", "python:*"]
    pull_policy = "always"       # if-not-present can hand a private image to a job with no rights to it
  [runners.cache]
    Type = "s3"
    Shared = true
    [runners.cache.s3]
      BucketName = "example-runner-cache"
      BucketLocation = "eu-west-1"
      AuthenticationType = "iam"   # instance role, no static keys
```

## Cache

Without `[runners.cache]`, cache stays on the machine that wrote it, so with several or autoscaled runners most jobs miss. Cache is an optimization: a job must still succeed when it is empty. Protected and unprotected refs get separate caches by default (`-protected` and `-non_protected` key suffixes); leave that on, or a branch can poison what `main` restores. `Shared = true` only shares between runners of one bucket; projects never share.

```yaml
test:
  image: node:24
  cache:
    key:
      files: [package-lock.json]
    fallback_keys: [npm-default]
    paths: [.npm/]
    policy: pull-push
  script: npm ci --cache .npm && npm test
```

## Building images without privileged mode

`privileged = true` (needed by Docker-in-Docker) gives any job root on the host. Mounting the host Docker socket needs no privileged flag but is equivalent: a job can start a privileged container through the host daemon. Options, safest first:

1. Rootless BuildKit or Buildah in an ordinary container.
2. Docker-in-Docker on single-use autoscaled VMs, on a dedicated protected runner.

kaniko's original project is unmaintained and GitLab does not support the community fork.

```yaml
build-image:
  image:
    name: moby/buildkit:rootless
    entrypoint: [""]          # otherwise the daemon starts and the job hangs
  variables:
    BUILDKITD_FLAGS: --oci-worker-no-process-sandbox
  before_script:
    - mkdir -p ~/.docker
    - echo "{\"auths\":{\"$CI_REGISTRY\":{\"username\":\"$CI_REGISTRY_USER\",\"password\":\"$CI_REGISTRY_PASSWORD\"}}}" > ~/.docker/config.json
  script:
    - |
      buildctl-daemonless.sh build \
        --frontend dockerfile.v0 \
        --local context=. --local dockerfile=. \
        --output type=image,name=$CI_REGISTRY_IMAGE:$CI_COMMIT_SHA,push=true
```

On a self-managed Docker executor this fails with `fork/exec /proc/self/exe: operation not permitted`: the default seccomp or AppArmor profile blocks user namespaces. Add a custom seccomp profile through `security_opt` rather than `seccomp:unconfined`, or use rootless Buildah.

## Autoscaling

Docker Autoscaler and Instance executors use fleeting plugins (`gitlab-runner fleeting install`). One job per instance and one use per instance gives each job a clean VM.

```toml
concurrent = 10

[[runners]]
  name = "autoscale"
  url = "https://gitlab.example.com"
  token = "glrt-REPLACE_ME"
  executor = "docker-autoscaler"
  [runners.docker]
    image = "alpine:3.22"
  [runners.autoscaler]
    plugin = "aws"                 # googlecloud and azure plugins also exist
    capacity_per_instance = 1
    max_use_count = 1
    max_instances = 10             # concurrent = max_instances x capacity_per_instance
    [runners.autoscaler.plugin_config]
      name = "runner-asg"          # an Auto Scaling group with its own scaling disabled
    [runners.autoscaler.connector_config]
      username = "ec2-user"
    [[runners.autoscaler.policy]]
      idle_count = 2
      idle_time = "20m0s"
```

Give each runner manager its own scaling group, and run two managers with the same tags to survive the loss of one. Keep the manager on a separate host from the jobs.
