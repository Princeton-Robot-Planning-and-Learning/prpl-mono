"""Codex configuration, per-attempt metrics and retry results adapted from Robocode."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SandboxConfig:
    """The remaining limits apply to a single attempt in a query."""

    sandbox_dir: Path
    max_budget_usd: float = 0.0
    max_turns: int = 0
    prompt: str = ""
    model: str = "gpt-6-astra"
    system_prompt: str = ""
    output_filename: str | None = None
    resume_previous_session: bool = False
    docker_image: str = "prpl-agent-sandbox"
    extra_network_domains: tuple[str, ...] = ()
    strict_firewall: bool = False
    host_port: int | None = None
    timeout: float = 3600
    # A new user query may continue the conversation with a new allowance.
    follow_up: bool = False


@dataclass(frozen=True)
class GenerationMetrics:
    """Attempt statistics, with earlier interrupted attempts tracked separately."""

    wall_time_s: float | None = None
    cli_duration_ms: int | None = None

    num_turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    num_tool_calls: int = 0
    num_autocompactions: int = 0

    turn_limit_hit: bool = False
    output_token_limit_hit: bool = False
    prompt_too_long_hit: bool = False
    api_error_hit: bool = False
    stop_reason: str | None = None
    model_usage: dict[str, Any] = field(default_factory=dict)
    # Retryable interruptions. The loop resumes with only the remaining budget;
    # rate limits wait for the usage window, output-token overflows retry
    # immediately, oversized prompts first run /compact, incomplete Codex
    # training resumes immediately, and transient server errors (5xx) retry
    # after a short backoff. Keep prior-attempt metrics separate from the
    # final attempt so affected generations can be identified in analysis.
    rate_limit_retries: int = 0
    output_token_retries: int = 0
    prompt_too_long_retries: int = 0
    api_error_retries: int = 0
    unconfirmed_solution_retries: int = 0
    aborted_tokens: int = 0
    aborted_cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        """Sum of input, output, and cache read/creation tokens."""
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_creation_tokens
        )


@dataclass(frozen=True)
class SandboxResult:
    """Result from a sandboxed agent run."""

    success: bool
    output_file: Path | None
    error: str | None
    total_cost_usd: float | None = None
    rate_limit_reset: str | None = None  # e.g. "3am" from usage limit message
    output_token_limit_hit: bool = False
    prompt_too_long_hit: bool = False
    unconfirmed_solution: bool = False
    # A transient server-side API failure (5xx) ended the session early.
    api_error_hit: bool = False
    generation_metrics: GenerationMetrics | None = None
    text: str = ""
    thread_id: str | None = None


@dataclass(frozen=True)
class _StreamParseResult:
    """Intermediate result from parsing agent CLI stream output."""

    is_error: bool
    error_text: str | None
    num_turns: int
    total_cost: float | None
    text: str = ""
    thread_id: str | None = None
    rate_limit_reset: str | None = None  # e.g. "3am" parsed from usage message
    output_token_limit_hit: bool = False
    prompt_too_long_hit: bool = False
    unconfirmed_solution: bool = False
    api_error_hit: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    num_tool_calls: int = 0
    num_autocompactions: int = 0

    turn_limit_hit: bool = False
    cli_duration_ms: int | None = None

    stop_reason: str | None = None
    model_usage: dict[str, Any] = field(default_factory=dict)
