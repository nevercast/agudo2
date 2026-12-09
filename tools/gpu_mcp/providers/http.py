"""Shared async httpx JSON transport for cloud GPU providers."""
from __future__ import annotations

from typing import Any

import httpx


def _safe_parse_json(resp: httpx.Response) -> Any:
    try:
        return resp.json()
    except ValueError:
        text = resp.text[:400].strip()
        return {"error": text or f"HTTP {resp.status_code}"}


class HttpxTransport:
    """Async httpx-backed HTTP JSON transport shared across providers."""

    def __init__(self, client: httpx.AsyncClient | None = None) -> None:
        self._client = client

    async def request_json(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any] | None,
        timeout_s: float,
    ) -> tuple[int, Any]:
        if self._client is not None:
            resp = await self._client.request(
                method,
                url,
                headers=headers,
                json=payload,
                timeout=timeout_s,
                follow_redirects=True,
            )
            return resp.status_code, _safe_parse_json(resp)

        async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
            resp = await client.request(
                method,
                url,
                headers=headers,
                json=payload,
                timeout=timeout_s,
            )
            return resp.status_code, _safe_parse_json(resp)
