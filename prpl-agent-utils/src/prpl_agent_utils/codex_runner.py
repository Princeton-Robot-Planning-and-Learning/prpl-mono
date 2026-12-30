"""Launch Codex using the PRPL Docker sandbox and Robocode's session layout."""

from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from prpl_agent_utils.codex import CodexBackend
from prpl_agent_utils.codex_auth import sandbox_codex_sessions, throwaway_codex_home
from prpl_agent_utils.codex_types import (
    GenerationMetrics,
    SandboxConfig,
    SandboxResult,
    _StreamParseResult,
)
from prpl_agent_utils.sandbox import build_docker_run_cmd, commit_sandbox_changes

_DOMAINS = ("api.openai.com", "chatgpt.com", "ab.chatgpt.com")


@contextmanager
def docker_codex_auth() -> Iterator[list[str]]:
    """Forward an explicit Codex API key or mount a throwaway credentials-only home."""
    if os.environ.get("CODEX_API_KEY"):
        yield ["-e", "CODEX_API_KEY"]
    else:
        with throwaway_codex_home() as codex_home:
            yield ["-v", f"{codex_home.resolve()}:/home/node/.codex"]


def _stream_result_to_sandbox_result(
    stream: _StreamParseResult,
    sandbox_dir: Path,
    output_filename: str | None,
    wall_time_s: float | None = None,
) -> SandboxResult:
    """Keep the last saved result at the budget cutoff."""
    output = sandbox_dir / output_filename if output_filename else None
    saved = output is None or output.is_file()
    success = saved and (
        not stream.is_error or stream.stop_reason == "error_max_budget_usd"
    )
    metrics = GenerationMetrics(
        wall_time_s=wall_time_s,
        cli_duration_ms=stream.cli_duration_ms,
        num_turns=stream.num_turns,
        input_tokens=stream.input_tokens,
        output_tokens=stream.output_tokens,
        cache_read_tokens=stream.cache_read_tokens,
        num_tool_calls=stream.num_tool_calls,
        num_autocompactions=stream.num_autocompactions,
        turn_limit_hit=stream.turn_limit_hit,
        output_token_limit_hit=stream.output_token_limit_hit,
        prompt_too_long_hit=stream.prompt_too_long_hit,
        api_error_hit=stream.api_error_hit,
        stop_reason=stream.stop_reason,
        model_usage=stream.model_usage,
    )
    return SandboxResult(
        success=success,
        output_file=output if saved else None,
        text=stream.text,
        thread_id=stream.thread_id,
        total_cost_usd=stream.total_cost,
        error=stream.error_text
        or (None if saved else f"Missing output: {output_filename}"),
        rate_limit_reset=stream.rate_limit_reset,
        output_token_limit_hit=stream.output_token_limit_hit,
        prompt_too_long_hit=stream.prompt_too_long_hit,
        unconfirmed_solution=stream.unconfirmed_solution,
        api_error_hit=stream.api_error_hit,
        generation_metrics=metrics,
    )


def _run_cli(
    cmd: list[str], config: SandboxConfig, backend: CodexBackend
) -> _StreamParseResult:
    """Enforce the wall-clock limit even while the CLI emits no events."""
    container_name = cmd[cmd.index("--name") + 1]
    with (
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stderr_file,
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stdin_file,
    ):
        stdin_file.write(backend.stdin_text(config))
        stdin_file.seek(0)
        with subprocess.Popen(
            cmd,
            stdin=stdin_file,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            text=True,
            encoding="utf-8",
        ) as proc:
            timed_out = threading.Event()

            def stop() -> None:
                timed_out.set()
                proc.kill()

            timer = threading.Timer(config.timeout, stop)
            timer.start()
            try:
                stream = backend.parse_stream(proc, stderr_file=stderr_file)
            finally:
                timer.cancel()
                timer.join()
                if proc.poll() is None:
                    proc.kill()
                subprocess.run(
                    ["docker", "rm", "-f", container_name],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                    timeout=20,
                )
            if timed_out.is_set():
                raise TimeoutError("Codex query timed out")
            return stream


def run_agent_in_docker_sandbox(
    config: SandboxConfig, backend: CodexBackend
) -> SandboxResult:
    """Run one attempt with a sandbox-local session store across containers."""
    sandbox = config.sandbox_dir.resolve()
    sessions_dir = sandbox_codex_sessions(sandbox)
    cli = backend.build_cli_cmd(config)
    env_vars = {"CODEX_HOME": "/home/node/.codex"}
    if config.strict_firewall:
        env_vars["PRPL_AGENT_FIREWALL_STRICT"] = "1"
        if config.host_port is not None:
            env_vars["PRPL_AGENT_FIREWALL_HOST_PORT"] = str(config.host_port)

    # Preserve project instructions across the generated budget prompts.
    instructions = sandbox / "AGENTS.md"
    if instructions.is_symlink():
        raise ValueError("Refusing to overwrite linked instructions")
    original = instructions.read_bytes() if instructions.exists() else None
    with docker_codex_auth() as auth_args:
        try:
            backend.setup_sandbox_files(config)
            cmd = build_docker_run_cmd(
                sandbox,
                config.docker_image,
                [
                    *auth_args,
                    "-i",
                    "-v",
                    f"{sandbox}/.git:/sandbox/.git:ro",
                    "-v",
                    f"{instructions}:/sandbox/AGENTS.md:ro",
                ],
                env_vars,
                extra_network_domains=(*_DOMAINS, *config.extra_network_domains),
                session_mount=(sessions_dir, "/home/node/.codex/sessions"),
            )
            wall_start = time.monotonic()
            stream = _run_cli(cmd + cli, config, backend)
            wall_time_s = time.monotonic() - wall_start
        finally:
            instructions.unlink(missing_ok=True)
            if original is not None:
                instructions.write_bytes(original)

    commit_sandbox_changes(sandbox, "auto-commit after agent attempt")
    return _stream_result_to_sandbox_result(
        stream, sandbox, config.output_filename, wall_time_s=wall_time_s
    )
