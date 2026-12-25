#!/usr/bin/env python3
"""SessionStart hook for science-suite.

Detects computation environment: JAX, GPU, Julia env.
"""

import json
import shutil
import subprocess
import sys

from _hook_io import read_payload, untrusted, wrap_context

# Both probes must fit inside the hook's own 10s budget declared in hooks.json.
PROBE_TIMEOUT = 3
JAX_PROBE = "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('jax') else 1)"


def detect_compute_env() -> dict:
    """Detect available compute resources."""
    env: dict[str, object] = {"jax": False, "gpu": False, "julia": False}

    try:
        # find_spec, not jax.devices() — presence detection must not initialize
        # a CUDA context. Run out-of-process to probe the same python3 as before.
        result = subprocess.run(
            ["python3", "-c", JAX_PROBE],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT,
            check=False,
        )
        env["jax"] = result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass

    env["gpu"] = shutil.which("nvidia-smi") is not None

    if shutil.which("julia"):
        env["julia"] = True
        try:
            result = subprocess.run(
                # --version skips runtime startup: ~20 ms against ~250 ms for `-e`.
                ["julia", "--version"],
                capture_output=True,
                text=True,
                timeout=PROBE_TIMEOUT,
                check=False,
            )
            if result.returncode == 0:
                env["julia_version"] = result.stdout.strip().removeprefix(
                    "julia version "
                )
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass

    return env


def main() -> None:
    """Detect the compute environment."""
    try:
        read_payload()
        env = detect_compute_env()

        parts = []
        if env["jax"]:
            parts.append("JAX available")
        if env["gpu"]:
            parts.append("GPU detected")
        if env["julia"]:
            version = env.get("julia_version", "unknown")
            parts.append(f"Julia {untrusted(version, limit=40)}")

        context = ". ".join(parts) if parts else "No scientific compute stack detected"
        ctx = f"Science compute env: {context}"
        result = wrap_context("SessionStart", ctx)
        json.dump(result, sys.stdout)
    except Exception as e:
        print(f"SessionStart hook error: {e}", file=sys.stderr)
        json.dump(
            {},
            sys.stdout,
        )


if __name__ == "__main__":
    main()
