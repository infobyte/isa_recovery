"""Structured logging setup — splits pipeline output into focused log files.

Output structure:
  pipeline.log          — general pipeline flow (root logger)
  errors.log            — ERROR+ from any logger
  knowledge_base.log    — KB creates/confirms/refutes/deprecations
  isa_database.log      — ISA DB adds/merges/rejects/conflicts
  unknown.log           — unknown queue rebuilds
  agents/               — per-agent conversation logs
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents.events import (
    AgentEndEvent,
    AgentEvent,
    AgentStartEvent,
    LLMCallCompletedEvent,
    LLMRequestEvent,
    LLMResponseEvent,
    RateLimitEvent,
    ToolCallEvent,
    ToolResultEvent,
)

# ---------------------------------------------------------------------------
# Named loggers for domain logs (imported by agent nodes)
# ---------------------------------------------------------------------------

kb_logger = logging.getLogger("kb")
isadb_logger = logging.getLogger("isadb")
unknown_logger = logging.getLogger("unknown")


# ---------------------------------------------------------------------------
# Error-only filter (for errors.log handler)
# ---------------------------------------------------------------------------

class _ErrorFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.ERROR


# ---------------------------------------------------------------------------
# Pipeline logging setup
# ---------------------------------------------------------------------------

def setup_pipeline_logging(
    output_dir: str | Path,
    level: int = logging.DEBUG,
    headless: bool = False,
) -> None:
    """Configure structured logging with per-domain log files.

    Creates:
      output_dir/pipeline.log          — root logger
      output_dir/errors.log            — ERROR+ from any logger
      output_dir/knowledge_base.log    — "kb" logger
      output_dir/isa_database.log      — "isadb" logger
      output_dir/unknown.log           — "unknown" logger
    """
    log_dir = Path(output_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    # --- Root logger → pipeline.log (+ stderr if headless) ---
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)

    pipeline_handler = logging.FileHandler(log_dir / "pipeline.log")
    pipeline_handler.setFormatter(fmt)
    root.addHandler(pipeline_handler)

    if headless:
        import sys
        stderr_handler = logging.StreamHandler(sys.stderr)
        stderr_handler.setFormatter(fmt)
        root.addHandler(stderr_handler)

    # --- Error filter handler → errors.log ---
    error_handler = logging.FileHandler(log_dir / "errors.log")
    error_handler.setFormatter(fmt)
    error_handler.addFilter(_ErrorFilter())
    root.addHandler(error_handler)

    # --- Domain loggers (propagate=False → skip pipeline.log) ---
    domain_fmt = logging.Formatter("%(asctime)s %(message)s")

    for logger_name, filename in [
        ("kb", "knowledge_base.log"),
        ("isadb", "isa_database.log"),
        ("unknown", "unknown.log"),
    ]:
        lg = logging.getLogger(logger_name)
        lg.handlers.clear()
        lg.setLevel(logging.DEBUG)
        lg.propagate = False
        fh = logging.FileHandler(log_dir / filename)
        fh.setFormatter(domain_fmt)
        lg.addHandler(fh)

    # --- Silence noisy third-party loggers ---
    for noisy in ("langgraph.checkpoint.serde", "httpcore", "httpx"):
        logging.getLogger(noisy).setLevel(logging.ERROR)


# ---------------------------------------------------------------------------
# Agent conversation logger (event callback → per-agent files)
# ---------------------------------------------------------------------------

class AgentConversationLogger:
    """Event callback that writes structured log lines to per-agent files.

    Usage: pass as a callback to agent_event_callback or EventMultiplexer.
    """

    def __init__(self, output_dir: str | Path) -> None:
        self._agents_dir = Path(output_dir) / "agents"
        self._agents_dir.mkdir(parents=True, exist_ok=True)
        self._loggers: dict[str, logging.Logger] = {}
        self._current_agent = ""
        self._current_iteration = 0

    def _get_logger(self, name: str) -> logging.Logger:
        if name not in self._loggers:
            lg = logging.getLogger(f"agent.{name}")
            lg.handlers.clear()
            lg.setLevel(logging.DEBUG)
            lg.propagate = False
            fh = logging.FileHandler(self._agents_dir / f"{name}.log")
            fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            lg.addHandler(fh)
            self._loggers[name] = lg
        return self._loggers[name]

    def __call__(self, event: AgentEvent) -> None:
        if isinstance(event, AgentStartEvent):
            self._current_agent = event.agent
            self._current_iteration = event.iteration
            lg = self._get_logger(event.agent)
            lg.info("=== %s iter=%d started ===", event.agent, event.iteration)

        elif isinstance(event, LLMRequestEvent):
            lg = self._get_logger(self._current_agent)
            msg = f"LLM_REQUEST step={event.step} messages={event.message_count}"
            if event.context_preview:
                msg += f"\n  context: {event.context_preview}"
            lg.info(msg)

        elif isinstance(event, LLMResponseEvent):
            lg = self._get_logger(self._current_agent)
            status = "FINAL" if event.is_final else f"tool_calls={event.tool_call_count}"
            msg = f"LLM_RESPONSE {status}"
            if event.text_preview:
                msg += f"\n  text: {event.text_preview}"
            lg.info(msg)

        elif isinstance(event, ToolCallEvent):
            lg = self._get_logger(self._current_agent)
            msg = f"TOOL_CALL {event.tool_name}"
            if event.args_preview:
                msg += f" args={event.args_preview}"
            lg.info(msg)

        elif isinstance(event, ToolResultEvent):
            lg = self._get_logger(self._current_agent)
            marker = "ERROR" if event.is_error else "OK"
            msg = f"TOOL_RESULT {event.tool_name} {marker}"
            if event.result_preview:
                msg += f" len={len(event.result_preview)}"
                msg += f"\n  {event.result_preview}"
            lg.info(msg)

        elif isinstance(event, RateLimitEvent):
            lg = self._get_logger(self._current_agent)
            lg.info(
                "RATE_LIMITED wait=%ds attempt=%d/%d",
                event.wait_seconds, event.attempt, event.max_attempts,
            )

        elif isinstance(event, AgentEndEvent):
            lg = self._get_logger(event.agent)
            lg.info("=== %s iter=%d done ===", event.agent, event.iteration)


# ---------------------------------------------------------------------------
# LLM call logger — writes full dialogue to llm_calls.jsonl
# ---------------------------------------------------------------------------

class LLMCallLogger:
    """Event callback that writes a JSONL line per LLM call.

    Captures the FULL system prompt, context, response, and tool calls with
    their full results. Used for post-run auditing and replay.
    """

    def __init__(self, output_dir: str | Path) -> None:
        self._path = Path(output_dir) / "llm_calls.jsonl"
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, event: AgentEvent) -> None:
        if not isinstance(event, LLMCallCompletedEvent):
            return
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent": event.agent,
            "iteration": event.iteration,
            "model": event.model,
            "latency_s": event.latency_s,
            "step_count": event.step_count,
            "system_prompt": event.system_prompt,
            "context": event.context,
            "response": event.response,
            "tool_calls": event.tool_calls,
        }
        try:
            with open(self._path, "a") as f:
                f.write(json.dumps(record, default=str) + "\n")
        except Exception:
            logging.getLogger(__name__).debug(
                "Failed to write LLM call log", exc_info=True,
            )


# ---------------------------------------------------------------------------
# Iteration summary logger — writes one JSONL line per iteration
# ---------------------------------------------------------------------------

class IterationSummaryLogger:
    """Writes IterationSummary objects to iterations.jsonl as they're created.

    Called directly by the supervisor node (not via events — needs structured data).
    """

    def __init__(self, output_dir: str | Path) -> None:
        self._path = Path(output_dir) / "iterations.jsonl"
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, summary: Any) -> None:
        """Write one iteration summary. `summary` is an IterationSummary dataclass."""
        from dataclasses import asdict, is_dataclass
        if is_dataclass(summary):
            data = asdict(summary)
        else:
            data = dict(summary) if isinstance(summary, dict) else {"summary": str(summary)}
        data["timestamp"] = datetime.now(timezone.utc).isoformat()
        try:
            with open(self._path, "a") as f:
                f.write(json.dumps(data, default=str) + "\n")
        except Exception:
            logging.getLogger(__name__).debug(
                "Failed to write iteration summary", exc_info=True,
            )


# ---------------------------------------------------------------------------
# Run manifest — single JSON with run metadata
# ---------------------------------------------------------------------------

class RunManifest:
    """Tracks run-level metadata and writes a final manifest JSON.

    Usage:
        manifest = RunManifest(output_dir, config)
        manifest.start()
        # ... pipeline runs ...
        manifest.record_llm_call("knowledge_manager")
        # ...
        manifest.finalize(state)
    """

    def __init__(self, output_dir: str | Path, config: Any = None) -> None:
        self._path = Path(output_dir) / "run_manifest.json"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._config = config
        self._started_at: str | None = None
        self._llm_calls_by_agent: dict[str, int] = {}
        self._tool_calls_total = 0
        self._errors = 0

    def start(self) -> None:
        self._started_at = datetime.now(timezone.utc).isoformat()
        self._write({
            "started_at": self._started_at,
            "status": "running",
            "config": self._snapshot_config(),
        })

    def _snapshot_config(self) -> dict:
        if self._config is None:
            return {}
        try:
            from dataclasses import asdict, is_dataclass
            if is_dataclass(self._config):
                return asdict(self._config)
        except Exception:
            pass
        return {}

    def __call__(self, event: AgentEvent) -> None:
        """Event callback — tracks LLM call counts from LLMCallCompletedEvent."""
        if isinstance(event, LLMCallCompletedEvent):
            self._llm_calls_by_agent[event.agent] = (
                self._llm_calls_by_agent.get(event.agent, 0) + 1
            )
            self._tool_calls_total += len(event.tool_calls)

    def finalize(self, state: dict | None = None) -> None:
        """Write the final manifest with summary stats from the pipeline state."""
        ended_at = datetime.now(timezone.utc).isoformat()
        clusters = (state or {}).get("clusters", {})

        # Count cluster statuses
        status_counts: dict[str, int] = {}
        for c in clusters.values():
            status = getattr(c, "status", None)
            if status is not None:
                status_name = status.value if hasattr(status, "value") else str(status)
                status_counts[status_name] = status_counts.get(status_name, 0) + 1

        # Count instructions
        total_instructions = sum(
            getattr(c, "member_count", 0) for c in clusters.values()
        )

        # KB stats
        knowledge = (state or {}).get("knowledge", {})
        kb_counts: dict[str, int] = {}
        for e in knowledge.values():
            cat = getattr(getattr(e, "category", None), "value", None)
            if cat:
                kb_counts[cat] = kb_counts.get(cat, 0) + 1

        manifest = {
            "started_at": self._started_at,
            "ended_at": ended_at,
            "status": "completed",
            "config": self._snapshot_config(),
            "final_coverage": (state or {}).get("coverage", 0.0),
            "total_iterations": (state or {}).get("iteration", 0),
            "total_clusters": len(clusters),
            "total_instructions": total_instructions,
            "cluster_status_counts": status_counts,
            "knowledge_entries_by_category": kb_counts,
            "total_knowledge_entries": len(knowledge),
            "llm_calls_by_agent": self._llm_calls_by_agent,
            "total_llm_calls": sum(self._llm_calls_by_agent.values()),
            "total_tool_calls": self._tool_calls_total,
        }
        self._write(manifest)

    def _write(self, data: dict) -> None:
        try:
            with open(self._path, "w") as f:
                json.dump(data, f, indent=2, default=str)
        except Exception:
            logging.getLogger(__name__).debug(
                "Failed to write run manifest", exc_info=True,
            )


# ---------------------------------------------------------------------------
# Domain logger helpers
# ---------------------------------------------------------------------------

def _json_compact(obj: Any) -> str:
    """JSON-serialize with default=str, compact."""
    return json.dumps(obj, default=str, separators=(",", ":"))


def log_kb_change(
    action: str,
    entry_id: str,
    agent: str,
    iteration: int,
    category: str = "",
    confidence: float = 0.0,
    reasoning: str = "",
    value: Any = None,
) -> None:
    """Log a knowledge base change to the 'kb' logger."""
    header = f"[{action}] {entry_id} | agent={agent} iter={iteration} conf={confidence}"
    lines = [header]
    if category or value is not None:
        lines.append(f"  category={category} value={_json_compact(value)}")
    if reasoning:
        lines.append(f"  reasoning: {reasoning}")
    kb_logger.info("\n".join(lines))


def log_isa_change(
    action: str,
    entry_id: str,
    agent: str,
    iteration: int,
    reasoning: str = "",
    entry_details: Any = None,
) -> None:
    """Log an ISA database change to the 'isadb' logger."""
    header = f"[{action}] {entry_id} | agent={agent} iter={iteration}"
    lines = [header]
    if entry_details is not None:
        lines.append(f"  {_json_compact(entry_details)}")
    if reasoning:
        lines.append(f"  reasoning: {reasoning}")
    isadb_logger.info("\n".join(lines))


def log_unknown_rebuild(
    iteration: int,
    agent: str,
    groups: list[dict],
) -> None:
    """Log an unknown queue rebuild to the 'unknown' logger."""
    total = sum(g.get("count", 0) for g in groups)
    header = f"[REBUILT] iter={iteration} agent={agent} | {len(groups)} groups, {total} total instructions"
    lines = [header]
    for i, g in enumerate(groups[:10], 1):
        lines.append(f"  {i}. {g.get('pattern', '?')} size={g.get('size', '?')} freq={g.get('count', '?')}")
    unknown_logger.info("\n".join(lines))
