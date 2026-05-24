"""Shared error handling: retry logic, error report creation, escalation."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Callable

from agents.events import RateLimitEvent, emit_event
from agents.state import AgentErrorReport, ErrorLogEntry

logger = logging.getLogger(__name__)

# Rate limit handling
MAX_RATE_LIMIT_WAITS = 4  # max times to wait-and-retry for rate limits
DEFAULT_RATE_LIMIT_WAIT = 65  # seconds (slightly over 1 minute)


def _is_rate_limit_error(exc: Exception) -> bool:
    """Check if an exception is a 429 rate limit error."""
    msg = str(exc).lower()
    return "rate_limit" in msg or "429" in msg


def _parse_retry_after(exc: Exception) -> int:
    """Try to extract wait time from rate limit error. Returns seconds."""
    msg = str(exc)
    # The error message sometimes embeds header info
    match = re.search(r"retry.after['\"]?:\s*['\"]?(\d+)", msg, re.IGNORECASE)
    if match:
        return int(match.group(1)) + 5  # small buffer
    return DEFAULT_RATE_LIMIT_WAIT

# Retry budgets per error type (from error-handling-strategy.md)
RETRY_BUDGETS: dict[str, int] = {
    "malformed_tool_call": 2,
    "unexpected_tool_result": 1,
    "tool_exception": 1,
    "insufficient_data": 1,
    "sleigh_compilation_error": 2,
    "no_correlation_found": 0,  # escalate immediately
    "coverage_regression": 0,   # escalate immediately
}


def get_max_retries(error_type: str, config_max: int = 2) -> int:
    """Get retry budget for an error type. Falls back to config default."""
    return RETRY_BUDGETS.get(error_type, config_max)


def create_error_report(
    agent: str,
    iteration: int,
    error_type: str,
    error_message: str,
    context: dict,
    attempts: list[dict],
    impact: str,
    suggested_actions: list[str],
) -> AgentErrorReport:
    """Create a structured error report for escalation to Supervisor."""
    return AgentErrorReport(
        agent=agent,
        iteration=iteration,
        error_type=error_type,
        error_message=error_message,
        context=context,
        self_resolution_attempts=attempts,
        impact=impact,
        suggested_actions=suggested_actions,
    )


def create_error_log_entry(
    agent: str,
    iteration: int,
    error_type: str,
    error_message: str,
    context: dict,
    attempts: list[dict] | None = None,
) -> ErrorLogEntry:
    """Create an error log entry for the pipeline error log."""
    return ErrorLogEntry(
        timestamp=datetime.now(timezone.utc).isoformat(),
        iteration=iteration,
        agent=agent,
        error_type=error_type,
        error_message=error_message,
        context=context,
        self_resolution_attempts=attempts or [],
    )


def try_with_retries(
    fn: Callable[..., Any],
    error_type: str,
    agent: str,
    iteration: int,
    context: dict,
    max_retries: int | None = None,
    vary_fn: Callable[[int], dict] | None = None,
) -> tuple[Any, list[dict]]:
    """Execute fn with retry logic per error-handling-strategy.md.

    Args:
        fn: callable to execute. On retry, receives kwargs from vary_fn.
        error_type: category from RETRY_BUDGETS.
        agent: agent name for logging.
        iteration: current pipeline iteration.
        context: what is being attempted (for error reports).
        max_retries: override retry budget (defaults to RETRY_BUDGETS).
        vary_fn: given retry number (1-based), returns kwargs dict for fn.
                 Required by spec: "vary approach between attempts".

    Returns:
        (result, attempts) where attempts is the list of failed attempts.

    Raises:
        The last exception if all retries exhausted.
    """
    budget = max_retries if max_retries is not None else get_max_retries(error_type)
    attempts: list[dict] = []
    last_error = None
    rate_limit_waits = 0

    attempt = 0
    while attempt <= budget:
        try:
            if attempt == 0:
                result = fn()
            elif vary_fn is not None:
                kwargs = vary_fn(attempt)
                result = fn(**kwargs)
            else:
                result = fn()
            return result, attempts
        except Exception as e:
            last_error = e

            # Rate limit: wait and retry without consuming retry budget
            if _is_rate_limit_error(e) and rate_limit_waits < MAX_RATE_LIMIT_WAITS:
                wait_secs = _parse_retry_after(e)
                rate_limit_waits += 1
                logger.warning(
                    "%s (iter %d): rate limit hit, waiting %ds before retry (%d/%d)…",
                    agent, iteration, wait_secs, rate_limit_waits, MAX_RATE_LIMIT_WAITS,
                )
                attempts.append({
                    "attempt": attempt + 1,
                    "action": f"rate_limit_wait ({wait_secs}s)",
                    "result": str(e),
                    "reasoning": f"Rate limit reached, waiting {wait_secs}s",
                })
                emit_event(RateLimitEvent(
                    wait_seconds=wait_secs,
                    attempt=rate_limit_waits,
                    max_attempts=MAX_RATE_LIMIT_WAITS,
                ))
                time.sleep(wait_secs)
                continue  # retry same attempt number (don't increment)

            attempt_record = {
                "attempt": attempt + 1,
                "action": f"{'initial' if attempt == 0 else 'retry'} attempt",
                "result": str(e),
                "reasoning": f"Attempt {attempt + 1}/{budget + 1} for {error_type}",
            }
            attempts.append(attempt_record)
            logger.warning(
                "%s (iter %d): %s attempt %d/%d failed: %s",
                agent, iteration, error_type, attempt + 1, budget + 1, e,
            )
            attempt += 1

    raise last_error  # type: ignore[misc]
