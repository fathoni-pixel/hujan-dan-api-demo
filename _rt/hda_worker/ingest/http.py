from __future__ import annotations

import httpx

USER_AGENT = "hujan-dan-api/0.1 (WebGIS kebencanaan Sumatera Selatan)"


def get_bytes(url: str, timeout: float = 120.0) -> bytes:
    with httpx.Client(timeout=timeout, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as c:
        r = c.get(url)
        r.raise_for_status()
        return r.content
