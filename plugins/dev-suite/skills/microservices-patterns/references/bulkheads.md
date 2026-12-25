# Bulkheads with timeout, retry and circuit breaker

A circuit breaker reacts after failures accumulate. A dependency that is merely slow produces none for a while, and every request waiting on it holds memory, a socket and a task until unrelated endpoints starve. A bulkhead caps the calls in flight per dependency and rejects the excess at once. It must reject, not queue: a queue in front of a slow dependency only moves the pile-up.

## Nesting order, outermost first

| Layer | Why it sits here |
|---|---|
| 1. Total deadline | The caller's budget covers every attempt and every backoff sleep |
| 2. Retry | Each attempt goes through the guards again, and backoff sleeps hold no slot |
| 3. Bulkhead | A local rejection never reaches the breaker, so your own saturation cannot open the circuit |
| 4. Circuit breaker | Sees only real calls, including per-attempt timeouts |
| 5. Attempt timeout | Frees the slot of a hung call and reports it as a failure |

Two orders that look reasonable and fail under load: bulkhead outside retry keeps a slot occupied while sleeping; breaker outside bulkhead counts `BulkheadFull` as a dependency failure and opens the circuit on a healthy service.

## Code

Python 3.11+ (`asyncio.timeout`); tested with httpx 0.29 and tenacity 9.2.

`CircuitBreaker` and `is_transient` are the definitions in [SKILL.md](../SKILL.md); save them as `resilience.py` with `import httpx`.

```python
# dependency.py
import asyncio

import httpx
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_random_exponential

from resilience import CircuitBreaker, is_transient


class BulkheadFull(Exception):
    """Rejected locally; the dependency was not called."""


class Bulkhead:
    def __init__(self, limit: int):
        self._slots = asyncio.Semaphore(limit)

    async def call(self, func):
        if self._slots.locked():  # no await before the acquire, so this check cannot race
            raise BulkheadFull
        async with self._slots:
            return await func()


def retryable(exc: BaseException) -> bool:
    return isinstance(exc, TimeoutError) or is_transient(exc)


class Dependency:
    """One instance per downstream service: its own pool, limit and breaker."""

    def __init__(self, base_url, limit=20, attempt_timeout=1.0, total_timeout=3.0, attempts=3, **client_kwargs):
        # timeout=None: asyncio.timeout below bounds the whole attempt. httpx timeouts are per read
        # and write, so a response that trickles in never trips them.
        self.client = httpx.AsyncClient(base_url=base_url, timeout=None,
                                        limits=httpx.Limits(max_connections=limit), **client_kwargs)
        self.bulkhead = Bulkhead(limit)
        self.breaker = CircuitBreaker()
        self.attempt_timeout = attempt_timeout
        self.total_timeout = total_timeout
        self.attempts = attempts

    async def get(self, path: str):  # retries assume an idempotent request
        async def attempt():
            async with asyncio.timeout(self.attempt_timeout):
                response = await self.client.get(path)
            if response.is_server_error:
                response.raise_for_status()  # counts against the breaker and is retried
            return response

        async with asyncio.timeout(self.total_timeout):
            async for retry in AsyncRetrying(
                    retry=retry_if_exception(retryable), stop=stop_after_attempt(self.attempts),
                    wait=wait_random_exponential(multiplier=0.1, max=1), reraise=True):
                with retry:
                    response = await self.bulkhead.call(lambda: self.breaker.call(attempt))
        response.raise_for_status()  # a 4xx is the caller's error: raised outside the breaker
        return response.json()
```

Map `BulkheadFull` and `CircuitOpen` to `503` with `Retry-After`, or to a degraded response.

## Load test

```python
# load_test.py
import asyncio
from collections import Counter

import httpx

from dependency import Dependency

LIMIT, peak, inflight = 10, 0, 0


async def handler(request):
    global peak, inflight
    if request.url.host == "fast":
        return httpx.Response(404 if request.url.path == "/missing" else 200, json={})
    inflight += 1
    peak = max(peak, inflight)
    try:
        await asyncio.sleep(60)  # hung dependency
    finally:
        inflight -= 1


async def main():
    mock = httpx.MockTransport(handler)
    slow = Dependency("http://slow", limit=LIMIT, attempt_timeout=0.2, total_timeout=1, transport=mock)
    fast = Dependency("http://fast", limit=LIMIT, transport=mock)

    async def outcome(dep):
        try:
            await dep.get("/x")
            return "ok"
        except Exception as exc:
            return type(exc).__name__

    hung = [asyncio.create_task(outcome(slow)) for _ in range(500)]
    await asyncio.sleep(0.05)
    healthy = [await outcome(fast) for _ in range(100)]
    for _ in range(20):  # a caller's bad requests must not open the circuit
        try:
            await fast.get("/missing")
        except httpx.HTTPStatusError:
            pass
    assert fast.breaker.state == "CLOSED"
    results = Counter(await asyncio.gather(*hung))
    print(peak, results, slow.breaker.state, Counter(healthy))
    assert peak == LIMIT
    assert results["BulkheadFull"] == 500 - LIMIT
    assert healthy == ["ok"] * 100
    assert slow.breaker.state == "OPEN"


asyncio.run(main())
```

## Settings that decide whether it works

- `attempt_timeout` must be well below `total_timeout`. If the outer deadline fires first it cancels the call, the breaker sees a cancellation rather than a failure, and a hung dependency never opens the circuit.
- Size the limit from Little's law: peak requests per second times p99 latency, per replica, plus headroom. Then check that replicas times limit is within what the dependency can take.
- One shared `AsyncClient` for all dependencies is the opposite of a bulkhead: they compete for one pool, and waiters queue until the pool timeout.
- Retries multiply load: 3 attempts at each of 3 layers is 27 calls to the bottom service. Retry at one layer.
- The limit is per process. A mesh can enforce it outside the code (Envoy `circuit_breakers` thresholds are concurrency limits).

Export the rejection count and calls in flight per dependency. A rejecting bulkhead is otherwise visible only as unexplained 503s.
