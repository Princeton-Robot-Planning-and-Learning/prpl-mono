"""Run the Codex CLI inside the PRPL Docker sandbox."""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from prpl_agent_utils.sandbox import build_docker_run_cmd
from prpl_agent_utils.structs import AgentResponse

_DOMAINS = ("api.openai.com", "chatgpt.com", "ab.chatgpt.com")


@dataclass(frozen=True)
class CodexPricing:
    """USD per million tokens. Defaults match Robocode's Astra accounting."""

    input: float = 10.0
    cached_input: float = 1.0
    output: float = 50.0

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(x) and x >= 0
            for x in (self.input, self.cached_input, self.output)
        ):
            raise ValueError("Expected finite nonnegative token prices")

    def cost(self, usage: dict[str, int]) -> float:
        """Charge cached input once, at its own rate."""
        cached = usage["cached_input_tokens"]
        return (
            (usage["input_tokens"] - cached) * self.input
            + cached * self.cached_input
            + usage["output_tokens"] * self.output
        ) / 1_000_000


class _Ledger:
    """Read each completed response once, including across resumed turns."""

    def __init__(self, sessions: Path, model: str) -> None:
        self.sessions = sessions
        self.model = model
        self.offsets: dict[Path, int] = {}
        self.responses: dict[str, dict[str, int]] = {}

    def _record(self, payload: dict[str, Any]) -> None:
        if payload["model"] != self.model:
            raise ValueError("Codex returned a different model")
        key = payload["response_id"]
        if not isinstance(key, str) or not key:
            raise ValueError("Missing Codex response ID")
        usage = {
            k: payload["usage"][k]
            for k in ("input_tokens", "cached_input_tokens", "output_tokens")
        }
        for n in usage.values():
            if not isinstance(n, int) or isinstance(n, bool) or n < 0:
                raise ValueError("Invalid Codex token counts")
        if usage["cached_input_tokens"] > usage["input_tokens"]:
            raise ValueError("Invalid Codex cached input count")
        if self.responses.setdefault(key, usage) != usage:
            raise ValueError("Conflicting usage for a Codex response")

    def update(self, *, final: bool = False) -> None:
        """Require complete records once the writer has finished."""
        paths = set(self.sessions.rglob("*.jsonl"))
        if self.offsets.keys() - paths:
            raise ValueError("Codex usage log disappeared")
        for path in paths:
            offset = self.offsets.get(path, 0)
            if path.is_symlink() or not path.is_file() or path.stat().st_size < offset:
                raise ValueError("Invalid or truncated Codex usage log")
            with path.open("rb") as stream:
                stream.seek(offset)
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        if final:
                            raise ValueError("Incomplete Codex usage log")
                        break
                    event = json.loads(line)
                    if event["type"] == "token_usage_record":
                        self._record(event["payload"])
                    self.offsets[path] = stream.tell()

    def usage(self, previous: set[str]) -> dict[str, int]:
        """Exclude prior turns even when a resumed CLI re-emits their records."""
        keys = self.responses.keys() - previous
        return {
            k: sum(self.responses[r][k] for r in keys)
            for k in ("input_tokens", "cached_input_tokens", "output_tokens")
        }


def _cli(model: str, effort: str, instructions: str, thread: str | None) -> list[str]:
    # Docker supplies the sandbox. Nested bubblewrap cannot create namespaces
    # after the entrypoint permanently drops privileges.
    args = [
        "codex",
        "exec",
        "--dangerously-bypass-approvals-and-sandbox",
        "--web-search",
        "disabled",
        "--effort",
        effort,
    ]
    for feature in (
        "apps",
        "plugins",
        "remote_plugin",
        "memories",
        "external_agent_memory_import",
        "hooks",
        "shell_snapshot",
        "multi_agent_v2",
    ):
        args.extend(["--disable", feature])
    if instructions:
        args.extend(["-c", "developer_instructions=" + json.dumps(instructions)])
    if thread:
        args.append("resume")
    else:
        args.extend(["--no-read-memories", "--no-subagents"])
    args.extend(["--model", model, "--ignore-user-config", "--json"])
    if thread:
        args.append(thread)
    return [*args, "-"]


def _copy_login(home: Path) -> None:
    source = Path(os.environ.get("CODEX_HOME", "~/.codex")).expanduser() / "auth.json"
    if not source.is_file():
        raise RuntimeError("Run 'codex login' with ChatGPT before using CodexAgent")
    auth = json.loads(source.read_text(encoding="utf-8"))
    tokens = auth.get("tokens")
    if (
        auth.get("auth_mode") != "chatgpt"
        or not isinstance(tokens, dict)
        or not tokens.get("access_token")
        or auth.get("OPENAI_API_KEY")
    ):
        raise RuntimeError("CodexAgent requires a ChatGPT login stored in auth.json")
    # Keep the reusable refresh credential on the host. An expired access
    # token needs to be renewed by the operator's own CLI.
    tokens["refresh_token"] = ""
    target = home / "auth.json"
    target.write_text(json.dumps(auth), encoding="utf-8")
    target.chmod(0o600)


def _parse(stream: IO[str], expected: str | None) -> tuple[str, str, int, str]:
    thread, text, tools, error = "", "", 0, ""
    stream.seek(0)
    for line in stream:
        if not line.endswith("\n"):
            break  # Container termination can interrupt the last JSON event.
        if not line.startswith("{"):
            continue  # The container entrypoint also writes status lines.
        event = json.loads(line)
        kind = event.get("type")
        if kind == "thread.started":
            thread = event["thread_id"]
            if expected and expected != thread:
                raise RuntimeError("Codex resumed the wrong thread")
        elif kind == "item.completed":
            item = event["item"]
            if item["type"] == "agent_message":
                text = item["text"]
            elif item["type"] in ("command_execution", "file_change"):
                tools += 1
        elif kind == "turn.failed":
            error = event["error"]["message"]
        elif kind == "turn.completed":
            return thread, text, tools, ""
    return thread, text, tools, error or "Incomplete Codex turn"


def _run(
    cmd: list[str],
    prompt: str,
    ledger: _Ledger,
    thread: str | None,
    pricing: CodexPricing,
    budget: float,
    timeout: float,
) -> AgentResponse:
    ledger.update()
    previous = set(ledger.responses)
    name = cmd[cmd.index("--name") + 1]
    start = time.monotonic()
    stopped = False
    with (
        tempfile.TemporaryFile("w+", encoding="utf-8") as source,
        tempfile.TemporaryFile("w+", encoding="utf-8") as output,
        tempfile.TemporaryFile("w+", encoding="utf-8") as errors,
    ):
        source.write(prompt)
        source.seek(0)
        with subprocess.Popen(cmd, stdin=source, stdout=output, stderr=errors) as proc:
            try:
                while proc.poll() is None:
                    ledger.update()
                    if 0 < budget <= pricing.cost(ledger.usage(previous)):
                        stopped = True
                        break
                    elapsed = time.monotonic() - start
                    if (
                        budget
                        and elapsed > 180
                        and len(ledger.responses) == len(previous)
                    ):
                        raise RuntimeError("Timed out waiting for Codex usage records")
                    if elapsed >= timeout:
                        raise TimeoutError("Codex query timed out")
                    time.sleep(0.25)
            finally:
                if proc.poll() is None:
                    try:
                        subprocess.run(
                            ["docker", "rm", "-f", name],
                            capture_output=True,
                            check=False,
                            timeout=20,
                        )
                    finally:
                        proc.kill()
        ledger.update(final=not stopped)
        usage = ledger.usage(previous)
        thread_id, text, calls, error = _parse(output, thread)
        if not stopped and (error or proc.returncode or not text or not thread_id):
            errors.seek(0)
            raise RuntimeError(
                f"Codex exited {proc.returncode}: {error} {errors.read()[-500:]}"
            )
        if not usage["input_tokens"]:
            raise RuntimeError("Codex did not record token usage")
        # A short turn may finish between polls.
        cost = pricing.cost(usage)
        stopped = stopped or 0 < budget <= cost
        return AgentResponse(
            text,
            {
                "thread_id": thread_id,
                "is_error": stopped,
                "stop_reason": "budget" if stopped else "success",
                "num_turns": len(ledger.responses) - len(previous),
                "num_tool_calls": calls,
                "total_cost_usd": cost,
                "model_usage": {ledger.model: usage},
            },
        )


@dataclass(frozen=True)
class CodexBackend:
    """Configuration shared by a Codex agent's queries."""

    image: str
    model: str
    effort: str
    instructions: str
    domains: tuple[str, ...]
    pricing: CodexPricing
    budget: float
    timeout: float

    def __post_init__(self) -> None:
        if self.timeout <= 0 or not math.isfinite(self.timeout):
            raise ValueError("Expected a positive finite timeout")
        if self.budget < 0 or not math.isfinite(self.budget):
            raise ValueError("Expected a finite nonnegative budget")

    def query(
        self, sandbox: Path, sessions: Path, thread: str | None, prompt: str
    ) -> AgentResponse:
        """Run one prompt in a fresh container with a disposable login copy."""
        with tempfile.TemporaryDirectory(prefix="prpl-codex-login-") as tmp:
            home = Path(tmp)
            _copy_login(home)
            # The host commits files after the container stops. Protect its git metadata.
            args = [
                "-i",
                "-v",
                f"{home.resolve()}:/home/node/.codex",
                "-v",
                f"{sandbox.resolve()}/.git:/sandbox/.git:ro",
            ]
            cmd = build_docker_run_cmd(
                sandbox,
                self.image,
                args,
                {"CODEX_HOME": "/home/node/.codex"},
                extra_network_domains=(*_DOMAINS, *self.domains),
                session_mount=(sessions, "/home/node/.codex/sessions"),
            )
            cmd.extend(_cli(self.model, self.effort, self.instructions, thread))
            return _run(
                cmd,
                prompt,
                _Ledger(sessions, self.model),
                thread,
                self.pricing,
                self.budget,
                self.timeout,
            )
