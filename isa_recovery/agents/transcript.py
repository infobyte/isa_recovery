"""File-based transcript writer for agent conversations."""

from __future__ import annotations

import logging
from pathlib import Path

from agents.events import (
    AgentEndEvent,
    AgentEvent,
    AgentStartEvent,
    LLMRequestEvent,
    LLMResponseEvent,
    RateLimitEvent,
    ToolCallEvent,
    ToolResultEvent,
)

logger = logging.getLogger(__name__)


class TranscriptWriter:
    """Accumulates markdown per agent, flushes to disk on AgentEndEvent."""

    def __init__(self, output_dir: str | Path) -> None:
        self._output_dir = Path(output_dir) / "conversations"
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._lines: list[str] = []
        self._current_agent: str = ""
        self._current_iteration: int = 0

    def __call__(self, event: AgentEvent) -> None:
        if isinstance(event, AgentStartEvent):
            self._current_agent = event.agent
            self._current_iteration = event.iteration
            self._lines = [
                f"# {event.agent} — iteration {event.iteration}\n",
            ]

        elif isinstance(event, LLMRequestEvent):
            self._lines.append(
                f"\n## LLM Request (step {event.step}, {event.message_count} messages)\n"
            )
            if event.context_preview:
                self._lines.append(f"```\n{event.context_preview}\n```\n")

        elif isinstance(event, LLMResponseEvent):
            status = "FINAL" if event.is_final else f"{event.tool_call_count} tool calls"
            self._lines.append(f"\n## LLM Response ({status})\n")
            if event.text_preview:
                self._lines.append(f"```\n{event.text_preview}\n```\n")

        elif isinstance(event, ToolCallEvent):
            self._lines.append(f"\n### Tool Call: `{event.tool_name}`\n")
            if event.args_preview:
                self._lines.append(f"```json\n{event.args_preview}\n```\n")

        elif isinstance(event, ToolResultEvent):
            marker = "ERROR" if event.is_error else "OK"
            self._lines.append(f"\n### Tool Result: `{event.tool_name}` [{marker}]\n")
            if event.result_preview:
                self._lines.append(f"```\n{event.result_preview}\n```\n")

        elif isinstance(event, RateLimitEvent):
            self._lines.append(
                f"\n> **Rate limited** — waiting {event.wait_seconds}s "
                f"({event.attempt}/{event.max_attempts})\n"
            )

        elif isinstance(event, AgentEndEvent):
            self._flush()

    def _flush(self) -> None:
        if not self._lines:
            return
        filename = f"{self._current_agent}_iter{self._current_iteration}.md"
        path = self._output_dir / filename
        path.write_text("\n".join(self._lines))
        logger.debug("Wrote transcript: %s", path)
        self._lines = []
