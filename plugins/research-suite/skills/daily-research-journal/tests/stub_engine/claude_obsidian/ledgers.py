"""Stand-in source-ID function: same shape as the engine's, not its URL canonicalisation."""

import hashlib


def stable_source_id(origin_kind: str, locator: str, content_sha256: str | None) -> str:
    digest = hashlib.sha256(
        f"{origin_kind.casefold()}\0{locator}\0{(content_sha256 or '').casefold()}".encode()
    ).hexdigest()
    return f"src-{digest[:20]}"
