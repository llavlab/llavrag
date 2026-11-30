"""HTTP JSON POST with retries (own transport; the macOS system proxy is bypassed for local services)."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
RETRY = (408, 429, 500, 502, 503, 504)


def post(url: str, payload: dict, timeout: float = 900.0, retries: int = 4, headers: dict | None = None) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode()
    h = {"Content-Type": "application/json", **(headers or {})}
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, data=body, headers=h, method="POST")
            with _OPENER.open(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code not in RETRY or attempt == retries:
                raise RuntimeError(f"HTTP {e.code} from {url}: {e.read()[:300]!r}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            if attempt == retries:
                raise RuntimeError(f"{url} unreachable after {retries} attempts: {e}") from None
        time.sleep(min(60, 5 * 2 ** (attempt - 1)))
    raise RuntimeError("unreachable")
