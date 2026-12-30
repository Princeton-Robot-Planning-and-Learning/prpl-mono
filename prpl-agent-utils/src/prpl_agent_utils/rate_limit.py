"""Helpers for resuming sandboxed agents after retryable interruptions."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from prpl_agent_utils.codex import CodexBackend
from prpl_agent_utils.codex_runner import run_agent_in_docker_sandbox
from prpl_agent_utils.codex_types import GenerationMetrics, SandboxConfig, SandboxResult

logger = logging.getLogger(__name__)

_DEFAULT_RESET_HOUR = 3  # fallback hour if we can't parse the reset time
# Subscription usage caps reset on a 5-hour window, so a wait longer than this
# means we mis-parsed the reset time. Cap the sleep; the retry loop re-checks.
_MAX_WAIT_SECS = 5.5 * 3600
# Avoid an infinite resume loop when a model repeatedly produces an oversized
# response, especially for configurations where both cost and turns are unlimited.
_MAX_OUTPUT_TOKEN_RETRIES = 2
_MAX_PROMPT_TOO_LONG_RETRIES = 2
# Transient server errors (overloaded, internal error) end the CLI session; back
# off briefly and resume it, since the outage usually clears within minutes.
_MAX_API_ERROR_RETRIES = 5
_API_ERROR_BACKOFF_SECS = (60, 120, 300, 600, 900)

_OUTPUT_TOKEN_RESUME_PROMPT = (
    "Continue the task from where the previous response was interrupted because it "
    "exceeded the output-token limit. Be concise: do not repeat prior reasoning or "
    "emit a long explanation. Use tools directly and finish the implementation."
)
_COMPACT_PROMPT = (
    "/compact Preserve the task requirements, decisions, failed approaches, and "
    "current implementation state. Drop verbose tool output and repeated reasoning."
)
_CONTEXT_RESUME_PROMPT = (
    "Continue the task from the compacted conversation. Inspect the current files, "
    "use tools directly, and finish the implementation concisely."
)
_API_ERROR_RESUME_PROMPT = (
    "Continue the task from where the previous request failed with a transient "
    "server error. Use tools directly and finish the implementation."
)


def parse_reset_time(reset_str: str) -> tuple[int, int, bool]:
    """Parse a reset message into (hour_24, minute, is_utc).

    Handles bare times like ``3am`` and minute-bearing times like ``1:30pm``
    as well as full usage-limit messages. The timezone flag matters because
    the box may not be in UTC.
    """
    text = reset_str.strip().lower()
    match = re.search(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)", text)
    if not match:
        return _DEFAULT_RESET_HOUR, 0, False
    hour = int(match.group(1))
    minute = int(match.group(2) or 0)
    period = match.group(3)
    if not 1 <= hour <= 12 or not 0 <= minute <= 59:
        return _DEFAULT_RESET_HOUR, 0, False
    if period == "am":
        hour = 0 if hour == 12 else hour
    else:
        hour = hour if hour == 12 else hour + 12
    return hour, minute, "utc" in text


def parse_reset_hour(reset_str: str) -> tuple[int, bool]:
    """Parse a reset message into (hour_24, is_utc), for compatibility."""
    hour, _minute, is_utc = parse_reset_time(reset_str)
    return hour, is_utc


def seconds_until_reset(
    reset_hour: int, is_utc: bool = False, reset_minute: int = 0
) -> float:
    """Return seconds until the given reset hour, capped at the window length.

    When ``is_utc`` the hour is interpreted in UTC (and compared against UTC
    now); otherwise it is local time. The result is clamped to _MAX_WAIT_SECS
    so a misparsed time cannot cause a multi-hour oversleep.
    """
    now = datetime.now(timezone.utc) if is_utc else datetime.now().astimezone()
    target = now.replace(
        hour=reset_hour, minute=reset_minute, second=0, microsecond=0
    ) + timedelta(minutes=5)
    if target <= now:
        target += timedelta(days=1)
    wait = (target - now).total_seconds()
    return min(wait, _MAX_WAIT_SECS)


def wait_for_rate_limit_reset(reset_message: str) -> None:
    """Sleep until Codex's reported usage reset, including a short grace period."""
    reset_hour, reset_minute, is_utc = parse_reset_time(reset_message)
    wait_secs = seconds_until_reset(reset_hour, is_utc, reset_minute)
    logger.warning(
        "Rate-limited (%s). Sleeping %.1f hours for reset at %02d:%02d %s "
        "(plus 5-minute grace) ...",
        reset_message,
        wait_secs / 3600,
        reset_hour,
        reset_minute,
        "UTC" if is_utc else "local",
    )
    time.sleep(wait_secs)
    logger.info("Woke up after rate-limit sleep; retrying...")


def _fold_retry_metrics(
    result: SandboxResult,
    aborted_tokens: int,
    aborted_cost: float,
    rate_limit_retries: int,
    output_token_retries: int = 0,
    prompt_too_long_retries: int = 0,
    unconfirmed_solution_retries: int = 0,
    continued_solution_cost: float = 0.0,
    api_error_retries: int = 0,
) -> SandboxResult:
    """Record discarded retryable attempts' counts and spend on *result*."""
    if (
        rate_limit_retries == 0
        and output_token_retries == 0
        and prompt_too_long_retries == 0
        and unconfirmed_solution_retries == 0
        and api_error_retries == 0
        and aborted_tokens == 0
        and aborted_cost == 0.0
    ):
        return result
    base = result.generation_metrics or GenerationMetrics()
    metrics = replace(
        base,
        rate_limit_retries=rate_limit_retries,
        output_token_retries=output_token_retries,
        prompt_too_long_retries=prompt_too_long_retries,
        unconfirmed_solution_retries=unconfirmed_solution_retries,
        api_error_retries=api_error_retries,
        aborted_tokens=aborted_tokens,
        aborted_cost_usd=aborted_cost,
    )
    total_cost = result.total_cost_usd
    if continued_solution_cost and total_cost is not None:
        total_cost += continued_solution_cost
    return replace(result, total_cost_usd=total_cost, generation_metrics=metrics)


def run_with_rate_limit_retry(
    active: SandboxConfig,
    backend: CodexBackend,
) -> SandboxResult:
    """Resume the interrupted session with its remaining dollar and turn limits."""
    original_budget = active.max_budget_usd
    original_turns = active.max_turns

    aborted_tokens = 0
    aborted_turns = 0
    aborted_cost = 0.0
    rate_limit_retries = 0
    output_token_retries = 0
    prompt_too_long_retries = 0
    unconfirmed_solution_retries = 0
    continued_solution_cost = 0.0
    api_error_retries = 0

    def finish(latest: SandboxResult) -> SandboxResult:
        return _fold_retry_metrics(
            latest,
            aborted_tokens,
            aborted_cost,
            rate_limit_retries,
            output_token_retries,
            prompt_too_long_retries,
            unconfirmed_solution_retries,
            continued_solution_cost,
            api_error_retries,
        )

    def budget_stop_reason(latest: SandboxResult) -> str | None:
        """Explain why another process cannot safely receive carried budget."""
        if original_budget > 0 and latest.total_cost_usd is None:
            return "the interrupted attempt did not report its cost"
        if 0 < original_budget <= aborted_cost:
            return "the dollar budget is exhausted"
        if 0 < original_turns <= aborted_turns:
            return "the turn budget is exhausted"
        return None

    while True:
        result = run_agent_in_docker_sandbox(active, backend)

        rate_limited = result.rate_limit_reset is not None
        output_token_limited = result.output_token_limit_hit
        prompt_too_long = result.prompt_too_long_hit
        unconfirmed_solution = result.unconfirmed_solution
        api_errored = result.api_error_hit
        if not any(
            (
                rate_limited,
                output_token_limited,
                prompt_too_long,
                unconfirmed_solution,
                api_errored,
            )
        ):
            return finish(result)

        if (
            original_budget > 0
            and result.total_cost_usd is not None
            and original_budget - aborted_cost - result.total_cost_usd <= 0.50 + 1e-9
        ):
            output_path = (
                active.sandbox_dir / active.output_filename
                if active.output_filename
                else None
            )
            saved = output_path.is_file() if output_path else bool(result.text)
            metrics = replace(
                result.generation_metrics or GenerationMetrics(),
                stop_reason="error_max_budget_usd",
            )
            return finish(
                replace(
                    result,
                    success=saved,
                    output_file=output_path if saved else None,
                    error="Codex remaining budget <= $0.50; not resuming",
                    rate_limit_reset=None,
                    output_token_limit_hit=False,
                    prompt_too_long_hit=False,
                    unconfirmed_solution=False,
                    api_error_hit=False,
                    generation_metrics=metrics,
                )
            )

        if rate_limited:
            rate_limit_retries += 1
        assert result.generation_metrics is not None
        aborted_tokens += result.generation_metrics.total_tokens
        aborted_turns += result.generation_metrics.num_turns
        aborted_cost += result.total_cost_usd or 0.0

        # Both CLI limits use zero to mean unlimited.  Never turn an exhausted
        # positive limit into zero on a retry, which would silently grant an
        # unbounded second run.  Likewise, without a reported cost we cannot
        # carry a positive dollar budget forward without changing the
        # experimental condition.
        reason = budget_stop_reason(result)
        if reason is not None:
            logger.warning("Not resuming interrupted run because %s.", reason)
            return finish(result)

        if output_token_limited and output_token_retries >= _MAX_OUTPUT_TOKEN_RETRIES:
            logger.warning(
                "Not resuming after output-token overflow: retry limit (%d) reached.",
                _MAX_OUTPUT_TOKEN_RETRIES,
            )
            return finish(result)

        if api_errored and api_error_retries >= _MAX_API_ERROR_RETRIES:
            logger.warning(
                "Not resuming after a transient API error: retry limit (%d) reached.",
                _MAX_API_ERROR_RETRIES,
            )
            return finish(result)

        if prompt_too_long and not rate_limited:
            if prompt_too_long_retries >= _MAX_PROMPT_TOO_LONG_RETRIES:
                logger.warning(
                    "Not resuming after an oversized prompt: compaction retry limit "
                    "(%d) reached.",
                    _MAX_PROMPT_TOO_LONG_RETRIES,
                )
                return finish(result)

            remaining_turns = original_turns - aborted_turns if original_turns else 0
            compact_config = replace(
                active,
                resume_previous_session=True,
                follow_up=False,
                prompt=_COMPACT_PROMPT,
                max_budget_usd=(
                    original_budget - aborted_cost if original_budget else 0.0
                ),
                max_turns=remaining_turns,
            )
            logger.warning(
                "Codex reported that its prompt is too long; compacting the "
                "isolated session before resuming (attempt %d/%d).",
                prompt_too_long_retries + 1,
                _MAX_PROMPT_TOO_LONG_RETRIES,
            )
            compact_result = run_agent_in_docker_sandbox(compact_config, backend)
            assert compact_result.generation_metrics is not None
            compact_metrics = compact_result.generation_metrics
            aborted_tokens += compact_metrics.total_tokens
            aborted_turns += compact_metrics.num_turns
            aborted_cost += compact_result.total_cost_usd or 0.0

            # The sandbox runner may report "output file not found" for the local
            # /compact command. The compact-boundary stream event is the reliable
            # success signal; other failures must not be mistaken for compaction.
            compacted = compact_metrics.num_autocompactions > 0
            reason = budget_stop_reason(compact_result)
            if not compacted or reason is not None:
                if reason is None:
                    reason = "Codex did not confirm that conversation compaction ran"
                logger.warning("Not resuming oversized prompt because %s.", reason)
                compact_result = replace(
                    compact_result,
                    prompt_too_long_hit=True,
                    generation_metrics=replace(
                        compact_metrics, prompt_too_long_hit=True
                    ),
                )
                return finish(compact_result)

            prompt_too_long_retries += 1
            remaining_turns = original_turns - aborted_turns if original_turns else 0
            active = replace(
                compact_config,
                prompt=_CONTEXT_RESUME_PROMPT,
                max_budget_usd=(
                    original_budget - aborted_cost if original_budget else 0.0
                ),
                max_turns=remaining_turns,
            )
            continue

        if unconfirmed_solution:
            unconfirmed_solution_retries += 1
            continued_solution_cost += result.total_cost_usd or 0.0
            logger.warning(
                "Codex stopped without confirming high confidence in the solution; "
                "resuming with remaining budget."
            )
            resume_prompt = active.prompt
        elif rate_limited:
            assert result.rate_limit_reset is not None
            wait_for_rate_limit_reset(result.rate_limit_reset)
            resume_prompt = active.prompt
        elif api_errored:
            wait_secs = _API_ERROR_BACKOFF_SECS[
                min(api_error_retries, len(_API_ERROR_BACKOFF_SECS) - 1)
            ]
            api_error_retries += 1
            logger.warning(
                "Codex reported a transient API error (%s); resuming with remaining "
                "budget in %d s (attempt %d/%d).",
                result.error,
                wait_secs,
                api_error_retries,
                _MAX_API_ERROR_RETRIES,
            )
            time.sleep(wait_secs)
            resume_prompt = _API_ERROR_RESUME_PROMPT
        else:
            output_token_retries += 1
            logger.warning(
                "Codex exceeded its output-token maximum; resuming with remaining "
                "budget (attempt %d/%d).",
                output_token_retries,
                _MAX_OUTPUT_TOKEN_RETRIES,
            )
            resume_prompt = _OUTPUT_TOKEN_RESUME_PROMPT

        # Zero means unlimited for both fields; exhausted positive limits were
        # handled above, so every finite remainder here is strictly positive.
        remaining_turns = original_turns - aborted_turns if original_turns else 0
        active = replace(
            active,
            resume_previous_session=True,
            follow_up=False,
            prompt=resume_prompt,
            max_budget_usd=original_budget - aborted_cost if original_budget else 0.0,
            max_turns=remaining_turns,
        )
