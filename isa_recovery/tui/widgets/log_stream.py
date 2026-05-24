"""Log stream widget — wraps RichLog for agent activity display."""

from __future__ import annotations

from collections import deque

from rich.text import Text
from textual.widgets import RichLog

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
from isatools.models import AgentLogEntry


class LogStream(RichLog):
    """Appends formatted agent log entries. Optional max_lines for dashboard use."""

    def __init__(
        self,
        *,
        max_lines: int | None = None,
        name: str | None = None,
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        super().__init__(name=name, id=id, classes=classes, wrap=True, markup=True)
        self.max_lines = max_lines
        self._ring: deque[Text] = deque(maxlen=max_lines) if max_lines else None

    _DECISION_STYLES: dict[str, str] = {
        "continue": "bold green",
        "correct": "bold yellow",
        "escalate": "bold magenta",
        "terminate": "bold cyan",
    }

    def append_log(self, entry: AgentLogEntry) -> None:
        text = Text()
        text.append(f"[{entry.agent}]", style="bold cyan")
        text.append(f" iter {entry.iteration} ", style="dim")
        if entry.agent == "supervisor" and entry.output_summary.startswith("decision="):
            self._append_decision(text, entry.output_summary)
        else:
            text.append(entry.output_summary)
        if entry.knowledge_changes:
            text.append(f" | KB: {', '.join(entry.knowledge_changes)}", style="green")
        self._append_with_limit(text)

    def _append_decision(self, text: Text, summary: str) -> None:
        """Colorize 'decision=XYZ' prefix in supervisor log entries."""
        # summary looks like "decision=continue: reasoning..." or "decision=correct → re-run ..."
        prefix, _, rest = summary.partition(":")
        eq_idx = prefix.find("=")
        decision = prefix[eq_idx + 1:].split()[0] if eq_idx >= 0 else ""
        style = self._DECISION_STYLES.get(decision, "bold red")
        text.append(prefix, style=style)
        if rest:
            text.append(f":{rest}")

    def append_text(self, message: str, style: str = "") -> None:
        text = Text(message, style=style)
        self._append_with_limit(text)

    def _append_with_limit(self, text: Text) -> None:
        if self._ring is not None:
            overflow = len(self._ring) >= self._ring.maxlen
            self._ring.append(text)
            if overflow:
                self.clear()
                for t in self._ring:
                    self.write(t)
                return
        self.write(text)


def write_agent_event(log: LogStream, event: AgentEvent) -> Text:
    """Format an AgentEvent as Rich Text, write it to *log*, and return it."""
    text = Text()

    if isinstance(event, AgentStartEvent):
        text.append(
            f"{'═' * 3} [{event.agent}] iteration {event.iteration} {'═' * 30}",
            style="bold cyan",
        )
    elif isinstance(event, AgentEndEvent):
        text.append(
            f"{'─' * 3} [{event.agent}] done {'─' * 35}",
            style="dim cyan",
        )
    elif isinstance(event, LLMRequestEvent):
        text.append(
            f">> LLM request (step {event.step}, {event.message_count} messages)",
            style="yellow",
        )
        if event.context_preview:
            preview = event.context_preview[:500]
            text.append(f"\n   {preview}", style="dim")
    elif isinstance(event, LLMResponseEvent):
        style = "green" if event.is_final else "magenta"
        label = "final response" if event.is_final else f"{event.tool_call_count} tool calls"
        text.append(f"<< LLM response ({label})", style=style)
        if event.text_preview:
            text.append(f"\n   {event.text_preview}", style="dim")
    elif isinstance(event, ToolCallEvent):
        text.append("-> tool: ", style="blue")
        text.append(event.tool_name, style="bold blue")
        if event.args_preview:
            text.append(f"({event.args_preview})", style="dim blue")
    elif isinstance(event, ToolResultEvent):
        style = "red" if event.is_error else "green"
        text.append(f"<- {event.tool_name}: ", style=style)
        if event.result_preview:
            text.append(event.result_preview, style=f"dim {style}")
    elif isinstance(event, RateLimitEvent):
        text.append(
            f"!! Rate limited — cooling down {event.wait_seconds}s "
            f"({event.attempt}/{event.max_attempts})",
            style="bold red on dark_red",
        )

    log.write(text)
    return text
