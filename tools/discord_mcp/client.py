"""Async Discord REST API v10 client with policy guardrails and secret redaction."""
from __future__ import annotations

import json
import mimetypes
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote, urlencode

import anyio
import httpx

from tools.discord_mcp.config import DiscordConfig, redact_secret
from tools.discord_mcp.policy import DiscordAccessPolicy

MAX_ATTACHMENTS_PER_MESSAGE = 10
MAX_ATTACHMENT_BYTES = 8 * 1024 * 1024
MAX_TOTAL_ATTACHMENT_BYTES = 20 * 1024 * 1024

_CUSTOM_EMOJI_RE = re.compile(r"^<a?:(?P<name>[A-Za-z0-9_]+):(?P<id>\d{15,22})>$")
_RAW_CUSTOM_EMOJI_RE = re.compile(r"^[A-Za-z0-9_]+:\d{15,22}$")
_BLOCKED_EXACT_NAMES = frozenset({"id_rsa", "id_ed25519", "state.json"})
_BLOCKED_SUFFIXES = (".pem", ".key")


@dataclass(frozen=True, slots=True)
class AttachmentFile:
    """Validated local file payload ready for Discord multipart upload."""

    filename: str
    data: bytes
    content_type: str


def _is_sensitive_filename(filename: str) -> bool:
    lower = filename.strip().lower()
    if not lower:
        return True
    if lower == ".env" or (lower.startswith(".env.") and not lower.endswith(".example")):
        return True
    if lower in _BLOCKED_EXACT_NAMES or lower.startswith("state.json."):
        return True
    return lower.endswith(_BLOCKED_SUFFIXES)


def load_attachment_files(attachment_paths: Sequence[str] | None) -> list[AttachmentFile]:
    """Validate and read local attachment files (<= 10 files, <= 8 MiB each, <= 20 MiB total)."""
    if not attachment_paths:
        return []
    cleaned_paths = [str(p).strip() for p in attachment_paths if str(p).strip()]
    if not cleaned_paths:
        return []
    if len(cleaned_paths) > MAX_ATTACHMENTS_PER_MESSAGE:
        raise ValueError(
            f"Too many attachments ({len(cleaned_paths)}); Discord allows at most "
            f"{MAX_ATTACHMENTS_PER_MESSAGE} files per message."
        )

    loaded: list[AttachmentFile] = []
    total_bytes = 0
    for raw in cleaned_paths:
        path = Path(raw).expanduser().resolve()
        if _is_sensitive_filename(path.name):
            raise ValueError(f"Refusing to upload sensitive file {path.name!r} to Discord.")
        if not path.exists():
            raise FileNotFoundError(f"Attachment file not found: {raw}")
        if not path.is_file():
            raise ValueError(f"Attachment path is not a regular file: {raw}")
        size = path.stat().st_size
        if size > MAX_ATTACHMENT_BYTES:
            raise ValueError(
                f"Attachment {path.name!r} is {size} bytes, exceeding the {MAX_ATTACHMENT_BYTES}-byte (8 MiB) limit."
            )
        total_bytes += size
        if total_bytes > MAX_TOTAL_ATTACHMENT_BYTES:
            raise ValueError(
                f"Combined attachment size ({total_bytes} bytes) exceeds {MAX_TOTAL_ATTACHMENT_BYTES}-byte (20 MiB) limit."
            )
        data = path.read_bytes()
        mime_type, _ = mimetypes.guess_type(path.name)
        loaded.append(
            AttachmentFile(
                filename=path.name,
                data=data,
                content_type=mime_type or "application/octet-stream",
            )
        )
    return loaded


def normalize_reaction_emoji(emoji: str) -> str:
    """Validate and normalize a Unicode or custom Discord emoji (`name:id`)."""
    cleaned = str(emoji or "").strip()
    if not cleaned:
        raise ValueError("Reaction emoji cannot be empty.")
    custom_match = _CUSTOM_EMOJI_RE.match(cleaned)
    if custom_match:
        cleaned = f"{custom_match.group('name')}:{custom_match.group('id')}"
    elif not _RAW_CUSTOM_EMOJI_RE.match(cleaned):
        if len(cleaned) > 64 or any(bad in cleaned for bad in ("/", "\\", "?", "#", "@", "\r", "\n")):
            raise ValueError(f"Invalid Discord reaction emoji: {emoji!r}")
    return cleaned


def encode_reaction_emoji(emoji: str) -> str:
    """URL-encode a validated Discord reaction emoji for `/reactions/{emoji}/@me`."""
    return quote(normalize_reaction_emoji(emoji), safe=":")


class DiscordAPIError(RuntimeError):
    """Raised when the Discord REST API returns an error or transport failure."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class AsyncHttpTransport(Protocol):
    """Protocol for injectable HTTP transport in unit tests."""

    async def request_json(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any] | None,
        timeout_s: float,
    ) -> tuple[int, dict[str, str], Any]:
        ...

    async def request_multipart(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        data: dict[str, str],
        files: list[tuple[str, tuple[str, bytes, str]]],
        timeout_s: float,
    ) -> tuple[int, dict[str, str], Any]:
        ...


class HttpxDiscordTransport:
    """Production async transport backed by httpx.AsyncClient."""

    async def request_json(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any] | None,
        timeout_s: float,
    ) -> tuple[int, dict[str, str], Any]:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.request(method, url, headers=headers, json=payload)
            try:
                body = resp.json() if resp.content else None
            except Exception:
                body = resp.text
            return resp.status_code, dict(resp.headers), body

    async def request_multipart(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        data: dict[str, str],
        files: list[tuple[str, tuple[str, bytes, str]]],
        timeout_s: float,
    ) -> tuple[int, dict[str, str], Any]:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.request(method, url, headers=headers, data=data, files=files)
            try:
                body = resp.json() if resp.content else None
            except Exception:
                body = resp.text
            return resp.status_code, dict(resp.headers), body


class DiscordRestClient:
    """Guarded Discord REST API v10 client enforcing channel allowlist on every request."""

    def __init__(
        self,
        *,
        config: DiscordConfig,
        policy: DiscordAccessPolicy,
        transport: AsyncHttpTransport | None = None,
        max_rate_limit_retries: int = 2,
    ) -> None:
        self.config = config
        self.policy = policy
        self.transport: AsyncHttpTransport = transport or HttpxDiscordTransport()
        self.max_rate_limit_retries = max_rate_limit_retries

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
        attachments: Sequence[AttachmentFile] | None = None,
        verified_parent_id: str | None = None,
    ) -> Any:
        self.policy.assert_rest_path_allowed(
            method,
            path,
            verified_parent_id=verified_parent_id,
        )
        token = self.config.require_bot_token()
        query = ""
        if params:
            filtered = {k: v for k, v in params.items() if v is not None}
            if filtered:
                query = "?" + urlencode(filtered)

        url = f"{self.config.api_base_url}{path}{query}"
        headers = {
            "Authorization": f"Bot {token}",
            "User-Agent": "AgudoLabDiscordMCP (https://github.com/nevercast/agudo2, 1.0)",
        }
        has_attachments = bool(attachments)
        if payload is not None and not has_attachments:
            headers["Content-Type"] = "application/json"

        attempts = 0
        while True:
            try:
                if has_attachments:
                    body_payload = dict(payload or {})
                    body_payload["attachments"] = [
                        {"id": idx, "filename": att.filename}
                        for idx, att in enumerate(attachments or ())
                    ]
                    multipart_files = [
                        (f"files[{idx}]", (att.filename, att.data, att.content_type))
                        for idx, att in enumerate(attachments or ())
                    ]
                    status_code, resp_headers, body = await self.transport.request_multipart(
                        method.upper(),
                        url,
                        headers,
                        {"payload_json": json.dumps(body_payload)},
                        multipart_files,
                        self.config.request_timeout_s,
                    )
                else:
                    status_code, resp_headers, body = await self.transport.request_json(
                        method.upper(),
                        url,
                        headers,
                        payload,
                        self.config.request_timeout_s,
                    )
            except Exception as exc:
                safe_msg = redact_secret(
                    f"Discord API {method.upper()} {path} failed: {exc}",
                    token,
                    self.config.resolve_director_auth_token(),
                )
                raise DiscordAPIError(safe_msg) from exc

            if status_code == 429 and attempts < self.max_rate_limit_retries:
                retry_after = 1.0
                if isinstance(body, dict) and body.get("retry_after") is not None:
                    retry_after = float(body["retry_after"])
                elif "Retry-After" in resp_headers:
                    retry_after = float(resp_headers["Retry-After"])
                attempts += 1
                await anyio.sleep(min(max(retry_after, 0.05), 10.0))
                continue

            if status_code >= 400:
                detail = body
                if isinstance(body, dict):
                    detail = body.get("message") or body
                safe_detail = redact_secret(
                    str(detail),
                    token,
                    self.config.resolve_director_auth_token(),
                )
                raise DiscordAPIError(
                    f"Discord API {method.upper()} {path} returned HTTP {status_code}: {safe_detail}",
                    status_code=status_code,
                )

            return body

    async def get_channel(self, channel_id: str) -> dict[str, Any]:
        return await self.request("GET", f"/channels/{channel_id}")

    async def get_active_guild_threads(self, guild_id: str) -> dict[str, Any]:
        return await self.request("GET", f"/guilds/{guild_id}/threads/active")

    async def get_archived_public_threads(
        self,
        forum_channel_id: str,
        *,
        limit: int = 50,
        before: str | None = None,
    ) -> dict[str, Any]:
        return await self.request(
            "GET",
            f"/channels/{forum_channel_id}/threads/archived/public",
            params={"limit": limit, "before": before},
        )

    async def create_forum_thread(
        self,
        forum_channel_id: str,
        *,
        name: str,
        content: str,
        applied_tags: list[str] | None = None,
        auto_archive_duration: int = 10080,
        allowed_mentions: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        message_obj: dict[str, Any] = {
            "content": content,
            "allowed_mentions": allowed_mentions if allowed_mentions is not None else {"parse": []},
        }
        payload: dict[str, Any] = {
            "name": name,
            "auto_archive_duration": auto_archive_duration,
            "message": message_obj,
        }
        if applied_tags:
            payload["applied_tags"] = applied_tags
        return await self.request("POST", f"/channels/{forum_channel_id}/threads", payload=payload)

    async def patch_channel(
        self,
        channel_id: str,
        payload: dict[str, Any],
        *,
        verified_parent_id: str,
    ) -> dict[str, Any]:
        return await self.request(
            "PATCH",
            f"/channels/{channel_id}",
            payload=payload,
            verified_parent_id=verified_parent_id,
        )

    async def get_messages(
        self,
        channel_id: str,
        *,
        limit: int = 50,
        before: str | None = None,
        after: str | None = None,
        verified_parent_id: str | None = None,
    ) -> list[dict[str, Any]]:
        data = await self.request(
            "GET",
            f"/channels/{channel_id}/messages",
            params={"limit": limit, "before": before, "after": after},
            verified_parent_id=verified_parent_id,
        )
        return list(data or [])

    async def send_message(
        self,
        channel_id: str,
        *,
        content: str | None = None,
        embeds: list[dict[str, Any]] | None = None,
        allowed_mentions: dict[str, Any] | None = None,
        message_reference: dict[str, Any] | None = None,
        attachments: Sequence[AttachmentFile] | None = None,
        verified_parent_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "allowed_mentions": allowed_mentions if allowed_mentions is not None else {"parse": []},
        }
        if content is not None:
            payload["content"] = content
        if embeds:
            payload["embeds"] = embeds
        if message_reference:
            payload["message_reference"] = message_reference
        return await self.request(
            "POST",
            f"/channels/{channel_id}/messages",
            payload=payload,
            attachments=attachments,
            verified_parent_id=verified_parent_id,
        )

    async def get_message(
        self,
        channel_id: str,
        message_id: str,
        *,
        verified_parent_id: str | None = None,
    ) -> dict[str, Any]:
        return await self.request(
            "GET",
            f"/channels/{channel_id}/messages/{message_id}",
            verified_parent_id=verified_parent_id,
        )

    async def add_reaction(
        self,
        channel_id: str,
        message_id: str,
        emoji: str,
        *,
        verified_parent_id: str | None = None,
    ) -> None:
        encoded = encode_reaction_emoji(emoji)
        await self.request(
            "PUT",
            f"/channels/{channel_id}/messages/{message_id}/reactions/{encoded}/@me",
            verified_parent_id=verified_parent_id,
        )

    async def remove_own_reaction(
        self,
        channel_id: str,
        message_id: str,
        emoji: str,
        *,
        ignore_not_found: bool = True,
        verified_parent_id: str | None = None,
    ) -> bool:
        encoded = encode_reaction_emoji(emoji)
        try:
            await self.request(
                "DELETE",
                f"/channels/{channel_id}/messages/{message_id}/reactions/{encoded}/@me",
                verified_parent_id=verified_parent_id,
            )
            return True
        except DiscordAPIError as exc:
            if ignore_not_found and exc.status_code == 404:
                return False
            raise
