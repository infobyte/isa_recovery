"""Chat widget for supervisor conversation screen."""

from __future__ import annotations

from rich.text import Text
from textual.widgets import RichLog


class ChatWidget(RichLog):
    """Scrollable chat log using RichLog (same renderer as LogStream)."""

    def __init__(self, **kwargs) -> None:
        super().__init__(wrap=True, markup=True, **kwargs)

    def add_human_message(self, text: str) -> None:
        msg = Text()
        msg.append("You: ", style="bold green")
        msg.append(text)
        self.write(msg)

    def add_supervisor_message(self, text: str, tool_calls: list[dict] | None = None) -> None:
        msg = Text()
        msg.append("Supervisor: ", style="bold magenta")
        msg.append(text)
        for tc in (tool_calls or []):
            msg.append(f"\n  [tool: {tc.get('tool', '?')}]", style="dim")
        self.write(msg)
