"""Antigravity inbound message delivery bridge via documented `agentapi` CLI."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

from tools.discord_mcp.config import DiscordConfig, load_env_file, redact_secret

logger = logging.getLogger("discord_mcp.bridge")


class BridgeDeliveryError(RuntimeError):
    """Raised when delivering an inbound Discord #director message to Antigravity fails."""


@dataclass(frozen=True, slots=True)
class DeliveryResult:
    """Result of delivering an inbound message into the Director Antigravity conversation."""

    conversation_id: str
    mode: str
    command: list[str]
    stdout: str
    stderr: str


class SubprocessRunner(Protocol):
    """Async subprocess runner protocol for testing `AntigravityBridge` without live RPC."""

    async def run(
        self,
        argv: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> tuple[int, str, str]:
        ...


class StatusHttpTransport(Protocol):
    """Async JSON POST transport protocol for querying `ConversationService/GetConversation`."""

    async def post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float = 5.0,
    ) -> tuple[int, Any]:
        ...


class HttpxStatusTransport:
    """Default `httpx.AsyncClient` transport for local Antigravity `ConversationService` RPCs."""

    async def post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_s: float = 5.0,
    ) -> tuple[int, Any]:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(url, headers=headers, json=payload)
            try:
                body = resp.json() if resp.content else {}
            except Exception:
                body = {}
            return resp.status_code, body


class AsyncioSubprocessRunner:
    """Executes `agentapi` directly via CreateProcess/execve (never shell=True)."""

    async def run(
        self,
        argv: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise BridgeDeliveryError(
                f"Timed out after {timeout_s:.1f}s waiting for agentapi send-message."
            ) from exc
        return (
            int(proc.returncode or 0),
            stdout_b.decode("utf-8", errors="replace").strip(),
            stderr_b.decode("utf-8", errors="replace").strip(),
        )


def _extract_exe_from_bat(bat_path: Path) -> Path | None:
    """Read an Antigravity `agentapi.bat` shim to extract direct `language_server.exe` path."""
    try:
        text = bat_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    match = re.search(r'"([^"]+language_server(?:\.exe)?)"', text, flags=re.IGNORECASE)
    if not match:
        return None
    candidate = Path(match.group(1))
    return candidate if candidate.is_file() else None


def resolve_agentapi_prefix(explicit_path: str = "") -> list[str]:
    """Resolve the direct executable prefix for Antigravity `agentapi` CLI."""
    candidates: list[Path] = []
    for raw in (explicit_path, os.environ.get("ANTIGRAVITY_AGENTAPI_EXE", "")):
        if raw and raw.strip():
            candidates.append(Path(raw.strip()).expanduser())

    home = Path.home()
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        candidates.append(
            Path(local_app_data) / "Programs" / "antigravity" / "resources" / "bin" / "language_server.exe"
        )
    candidates.extend(
        [
            home / ".gemini" / "antigravity" / "bin" / "agentapi",
            home / ".gemini" / "antigravity" / "bin" / "agentapi.bat",
        ]
    )

    which_agentapi = shutil.which("agentapi")
    if which_agentapi:
        candidates.append(Path(which_agentapi))

    for candidate in candidates:
        if not candidate.is_file():
            continue
        lower_name = candidate.name.lower()
        if lower_name.startswith("language_server"):
            return [str(candidate), "agentapi"]
        if lower_name.endswith(".bat"):
            direct = _extract_exe_from_bat(candidate)
            if direct is not None:
                return [str(direct), "agentapi"]
        return [str(candidate)]

    raise BridgeDeliveryError(
        "Unable to locate Antigravity `agentapi` binary. Set ANTIGRAVITY_AGENTAPI_EXE or run "
        "this bridge inside Antigravity (e.g., as a sidecar or Antigravity terminal)."
    )


def _format_tagged_inbound_message(
    *,
    tag_prefix: str,
    author_name: str,
    author_id: str | int,
    content: str,
    attachments: Sequence[tuple[str, str]] = (),
    message_id: str | int | None = None,
) -> str:
    body = content.strip()
    parts: list[str] = []
    header = f"{tag_prefix} {author_name} (user:{author_id}):"
    if body:
        parts.append(f"{header}\n{body}")
    else:
        parts.append(header)

    if attachments:
        att_lines = [f"- {name}: {url}" for name, url in attachments]
        parts.append("Attachments:\n" + "\n".join(att_lines))

    if message_id is not None:
        parts.append(f"[discord_message_id:{message_id}]")

    return "\n\n".join(parts)


def format_inbound_discord_message(
    *,
    author_name: str,
    author_id: str | int,
    content: str,
    attachments: Sequence[tuple[str, str]] = (),
    message_id: str | int | None = None,
) -> str:
    """Format an allowlisted #director Discord message with `[via Discord #director]` tag."""
    return _format_tagged_inbound_message(
        tag_prefix="[via Discord #director]",
        author_name=author_name,
        author_id=author_id,
        content=content,
        attachments=attachments,
        message_id=message_id,
    )


def format_inbound_forum_mention(
    *,
    topic_id: str | int,
    topic_title: str,
    author_name: str,
    author_id: str | int,
    content: str,
    attachments: Sequence[tuple[str, str]] = (),
    message_id: str | int | None = None,
) -> str:
    """Format an allowlisted `@bot` mention in an `agents` Forum topic thread."""
    clean_title = (topic_title or "").strip() or "topic"
    return _format_tagged_inbound_message(
        tag_prefix=f"[via Discord agents/{clean_title} (topic_id:{topic_id})]",
        author_name=author_name,
        author_id=author_id,
        content=content,
        attachments=attachments,
        message_id=message_id,
    )


def _extract_agentapi_error(stdout: str, stderr: str) -> str:
    for stream in (stdout, stderr):
        if not stream:
            continue
        try:
            parsed = json.loads(stream)
            if isinstance(parsed, dict) and parsed.get("error"):
                return str(parsed["error"])
        except Exception:
            pass
    return stderr or stdout or "unknown error"


class AntigravityBridge:
    """Delivers allowlisted inbound `#director` and `agents` Forum `@mention` messages via `agentapi`."""

    def __init__(
        self,
        *,
        config: DiscordConfig,
        runner: SubprocessRunner | None = None,
        status_transport: StatusHttpTransport | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self.config = config
        self.runner: SubprocessRunner = runner or AsyncioSubprocessRunner()
        self.status_transport: StatusHttpTransport = status_transport or HttpxStatusTransport()
        self.timeout_s = float(config.bridge_timeout_s if timeout_s is None else timeout_s)

    def _build_antigravity_env(self) -> dict[str, str]:
        env = dict(os.environ)
        if self.config.env_file is not None:
            for key, val in load_env_file(self.config.env_file).items():
                if key.startswith("ANTIGRAVITY_") and val and not env.get(key):
                    env[key] = val
        return env

    async def get_director_run_state(self) -> str | None:
        """Query `ConversationService/GetConversation` for Research Director's `state.runState`."""
        env = self._build_antigravity_env()
        addr = (env.get("ANTIGRAVITY_LS_ADDRESS") or "").strip()
        csrf = (env.get("ANTIGRAVITY_CSRF_TOKEN") or "").strip()
        if not addr or not csrf:
            return None

        url = f"http://{addr}/product.v1.ConversationService/GetConversation"
        headers = {
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": csrf,
        }
        payload = {"conversationId": self.config.primary_director_conversation_id}
        try:
            status_code, body = await self.status_transport.post_json(
                url,
                headers=headers,
                payload=payload,
                timeout_s=5.0,
            )
        except Exception as exc:
            logger.debug("GetConversation failed: %s", redact_secret(str(exc), csrf))
            return None

        if status_code >= 400 or not isinstance(body, dict):
            logger.debug("GetConversation returned HTTP %s", status_code)
            return None
        state = body.get("state")
        if isinstance(state, dict):
            run_state = state.get("runState")
            if isinstance(run_state, str) and run_state.strip():
                return run_state.strip()
        return None

    def _build_args(
        self,
        prefix: list[str],
        *,
        as_user: bool,
        formatted_text: str,
        title: str = "[via Discord #director]",
    ) -> list[str]:
        target_conv = self.config.primary_director_conversation_id
        args = [*prefix, "send-message"]
        if as_user:
            args.append("--as-user")
            if self.config.bridge_model:
                args.append(f"--model={self.config.bridge_model}")
        else:
            args.append(f"--title={title}")
        args.extend([target_conv, formatted_text])
        return args

    async def _deliver_formatted(self, formatted: str, *, title: str) -> DeliveryResult:
        prefix = resolve_agentapi_prefix(self.config.agentapi_exe)
        mode_setting = self.config.bridge_as_user
        target_conv = self.config.primary_director_conversation_id

        env = self._build_antigravity_env()

        if mode_setting in ("auto", "true"):
            argv = self._build_args(prefix, as_user=True, formatted_text=formatted, title=title)
            rc, stdout, stderr = await self.runner.run(argv, env=env, timeout_s=self.timeout_s)
            if rc == 0:
                return DeliveryResult(
                    conversation_id=target_conv,
                    mode="as-user",
                    command=argv,
                    stdout=stdout,
                    stderr=stderr,
                )
            err = _extract_agentapi_error(stdout, stderr)
            is_sidecar_only = "only be used by a sidecar" in err.lower()
            if mode_setting == "true" or not is_sidecar_only:
                raise BridgeDeliveryError(
                    redact_secret(
                        f"agentapi send-message --as-user failed (rc={rc}): {err}",
                        self.config.bot_token,
                        self.config.resolve_director_auth_token(),
                    )
                )

        # Fallback (mode=auto outside sidecar) or explicit mode=false:
        argv = self._build_args(prefix, as_user=False, formatted_text=formatted, title=title)
        rc, stdout, stderr = await self.runner.run(argv, env=env, timeout_s=self.timeout_s)
        if rc != 0:
            err = _extract_agentapi_error(stdout, stderr)
            raise BridgeDeliveryError(
                redact_secret(
                    f"agentapi send-message failed (rc={rc}): {err}",
                    self.config.bot_token,
                    self.config.resolve_director_auth_token(),
                )
            )
        return DeliveryResult(
            conversation_id=target_conv,
            mode="agent-message",
            command=argv,
            stdout=stdout,
            stderr=stderr,
        )

    async def deliver_director_message(
        self,
        *,
        author_name: str,
        author_id: str | int,
        content: str,
        attachments: Sequence[tuple[str, str]] = (),
        message_id: str | int | None = None,
    ) -> DeliveryResult:
        formatted = format_inbound_discord_message(
            author_name=author_name,
            author_id=author_id,
            content=content,
            attachments=attachments,
            message_id=message_id,
        )
        return await self._deliver_formatted(formatted, title="[via Discord #director]")

    async def deliver_forum_mention(
        self,
        *,
        topic_id: str | int,
        topic_title: str,
        author_name: str,
        author_id: str | int,
        content: str,
        attachments: Sequence[tuple[str, str]] = (),
        message_id: str | int | None = None,
    ) -> DeliveryResult:
        formatted = format_inbound_forum_mention(
            topic_id=topic_id,
            topic_title=topic_title,
            author_name=author_name,
            author_id=author_id,
            content=content,
            attachments=attachments,
            message_id=message_id,
        )
        clean_title = (topic_title or "").strip() or "topic"
        return await self._deliver_formatted(
            formatted,
            title=f"[via Discord agents/{clean_title}]",
        )
