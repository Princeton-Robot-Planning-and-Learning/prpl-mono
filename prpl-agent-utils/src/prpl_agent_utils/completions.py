"""Tool-free Claude Code completions in disposable, per-conversation directories.

Session matching and retry rules adapted from Robocode's ClaudeCLIClient.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

from prpl_agent_utils.claude_auth import get_claude_oauth_token, sandbox_claude_config


@dataclass(frozen=True)
class Completion:
    """One reply, with the CLI's raw token counts and estimated usage cost."""

    text: str
    usage: dict[str, Any]
    model_usage: dict[str, Any]
    cost_usd: float | None


class ClaudeCLIError(RuntimeError):
    """The CLI failed or returned an incomplete response."""


@contextmanager
def _environment(
    root: Path, endpoint: tuple[str, str] | None, max_output_tokens: int | None
) -> Iterator[dict[str, str]]:
    """Keep the host's history, settings, API keys and provider overrides out."""
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL") if k in os.environ}
    env.update(
        HOME=str(root),
        TMPDIR=str(root / "tmp"),
        CLAUDE_CONFIG_DIR=str(root / ".claude"),
        CLAUDE_CODE_DISABLE_AUTO_MEMORY="1",
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
    )
    if max_output_tokens is not None:
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(max_output_tokens)
    if endpoint is not None:
        # A custom server must never receive the operator's Claude login.
        env["ANTHROPIC_BASE_URL"], env["ANTHROPIC_AUTH_TOKEN"] = endpoint
        yield env
    elif token := get_claude_oauth_token():
        env["CLAUDE_CODE_OAUTH_TOKEN"] = token
        yield env
    else:
        with sandbox_claude_config(root) as config:
            env["CLAUDE_CONFIG_DIR"] = str(config)
            yield env


def _reset_message(data: dict[str, Any]) -> str | None:
    message = data.get("result")
    if (
        data.get("api_error_status") == 429
        and isinstance(message, str)
        and "limit" in message.lower()
        and "reset" in message.lower()
    ):
        return message
    return None


class ClaudeCodeClient:
    """A sequential, text-only client. Use one context manager per trial.

    Only an exact continuation reuses a session. Independent samples and
    edited histories start in a new home, even when using the same client.
    This isolates CLI state, not arbitrary code execution. Never run generated
    code in the client's process or working directory.
    """

    def __init__(
        self,
        model: str,
        *,
        effort: str | None = None,
        max_output_tokens: int | None = None,
        max_thinking_tokens: int | None = None,
        command: str = "claude",
        label_first_message: bool = False,
        request_timeout: float = 1200,
        retry_attempts: int = 3,
        retry_wait_min: float = 2,
        retry_wait_max: float = 30,
        wait_for_reset: Callable[[str], None] | None = None,
        endpoint: tuple[str, str] | None = None,
    ) -> None:
        if endpoint is not None and not all(endpoint):
            raise ValueError("A custom endpoint requires both a URL and a token")
        self._args = [
            command,
            "-p",
            "--output-format",
            "json",
            "--model",
            model,
            "--safe-mode",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--tools",
            "",
            "--disallowedTools",
            "*",
            "--system-prompt",
            "",
        ]
        if effort is not None:
            self._args += ["--effort", effort]
        if max_thinking_tokens is not None:
            self._args += ["--max-thinking-tokens", str(max_thinking_tokens)]
        self._label_first_message = label_first_message
        self._endpoint = endpoint
        self._max_output = max_output_tokens
        self._request_timeout = request_timeout
        self._attempts = retry_attempts
        self._min_wait = retry_wait_min
        self._max_wait = retry_wait_max
        self._wait_for_reset = wait_for_reset
        self._home: tempfile.TemporaryDirectory[str] | None = None
        self._session: str | None = None
        self._history: list[dict[str, str]] = []

    def __enter__(self) -> ClaudeCodeClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Discard the conversation, including its on-disk transcript."""
        self._session = None
        self._history = []
        if self._home is not None:
            self._home.cleanup()
            self._home = None

    def complete(
        self, messages: Sequence[dict[str, str]], *, timeout: float | None = None
    ) -> Completion:
        """Complete a history ending in a user turn. Timeout bounds retries too."""
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("Expected a final user message")
        deadline = None if timeout is None else time.monotonic() + timeout
        args = self._args.copy()
        if self._session and list(messages[:-1]) == self._history:
            # A failed turn cannot advance the last successful transcript.
            args += ["--resume", self._session, "--fork-session"]
            prompt = messages[-1]["content"]
        else:
            self.close()
            self._home = tempfile.TemporaryDirectory()
            root = Path(self._home.name)
            (root / "work").mkdir()
            (root / "tmp").mkdir()
            prompt = (
                messages[0]["content"]
                if len(messages) == 1 and not self._label_first_message
                else "\n\n".join(
                    f"{m['role'].upper()}: {m['content']}" for m in messages
                )
            )
        assert self._home is not None
        try:
            data = self._request(Path(self._home.name), args, prompt, deadline)
            text = data.get("result")
            if (
                not isinstance(text, str)
                or not text
                or data.get("stop_reason") in ("max_tokens", "refusal")
            ):
                raise ClaudeCLIError("Claude did not return a complete text response")
            reply = Completion(
                text,
                data.get("usage", {}),
                data.get("modelUsage", {}),
                data.get("total_cost_usd"),
            )
            session = data.get("session_id")
            if not isinstance(session, str) or not session:
                raise ClaudeCLIError("Claude did not return a session ID")
            self._session = session
            self._history = [dict(m) for m in messages] + [
                {"role": "assistant", "content": text}
            ]
            return reply
        except BaseException:
            self.close()
            raise

    def _request(
        self, root: Path, args: list[str], prompt: str, deadline: float | None
    ) -> dict[str, Any]:
        """Retry only explicit, zero-cost rejections. Unknown cost is ambiguous."""
        attempt = 1
        while True:
            with _environment(root, self._endpoint, self._max_output) as env:
                remaining = self._request_timeout
                if deadline is not None:
                    remaining = min(remaining, deadline - time.monotonic())
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(args[0], 0)
                result = subprocess.run(
                    args,
                    input=prompt,
                    cwd=root / "work",
                    env=env,
                    timeout=remaining,
                    text=True,
                    capture_output=True,
                    check=False,
                )
            try:
                data = json.loads(result.stdout)
            except json.JSONDecodeError:
                data = None
            if not isinstance(data, dict):
                raise ClaudeCLIError(
                    f"Claude exited with status {result.returncode}: "
                    f"{result.stderr[:500]}"
                )
            if not result.returncode and not data.get("is_error"):
                return data
            if data.get("total_cost_usd") == 0:
                message = _reset_message(data)
                if message and self._wait_for_reset and deadline is None:
                    self._wait_for_reset(message)
                    continue
                status = data.get("api_error_status")
                if (
                    isinstance(status, int)
                    and 500 <= status < 600
                    and attempt < self._attempts
                ):
                    delay = random.uniform(
                        self._min_wait,
                        min(self._max_wait, 2 ** (attempt - 1) * self._min_wait),
                    )
                    if deadline is not None and time.monotonic() + delay >= deadline:
                        raise subprocess.TimeoutExpired(args[0], delay)
                    time.sleep(delay)
                    attempt += 1
                    continue
            reason = (
                data.get("result")
                or result.stderr
                or data.get("api_error_status")
                or "no diagnostic"
            )
            raise ClaudeCLIError(
                f"Claude exited with status {result.returncode}: {str(reason)[:500]}"
            )
