"""Agent conversations screen — per-agent view of LLM conversations."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.screen import Screen
from textual.widgets import Footer, Header, OptionList, Static
from textual.widgets.option_list import Option

from agents.events import (
    AgentEndEvent,
    AgentEvent,
    AgentStartEvent,
    LLMRequestEvent,
    LLMResponseEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from tui.widgets.log_stream import LogStream, write_agent_event

ALL_AGENTS = "__all__"

# Filter keys: label, event type, short name for status bar
_FILTERS = [
    ("1", "llm_request", LLMRequestEvent, "Req"),
    ("2", "llm_response", LLMResponseEvent, "Resp"),
    ("3", "tool_call", ToolCallEvent, "Tool→"),
    ("4", "tool_result", ToolResultEvent, "Tool←"),
]


class AgentConversationsScreen(Screen):
    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("tab", "toggle_focus", "Toggle Focus"),
        Binding("1", "toggle_filter('llm_request')", "Req"),
        Binding("2", "toggle_filter('llm_response')", "Resp"),
        Binding("3", "toggle_filter('tool_call')", "Tool→"),
        Binding("4", "toggle_filter('tool_result')", "Tool←"),
    ]

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._groups: dict[str, list[AgentEvent]] = {}
        self._current_live_agent: str = ""
        self._filters: dict[str, bool] = {
            "llm_request": True,
            "llm_response": True,
            "tool_call": True,
            "tool_result": True,
        }

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static(self._filter_status_text(), id="filter_status")
        with Horizontal(id="conversations_layout"):
            yield OptionList(id="agent_list")
            yield LogStream(id="agent_log")
        yield Footer()

    def _filter_status_text(self) -> str:
        """Build the filter status bar content."""
        parts: list[str] = []
        for key, name, _cls, label in _FILTERS:
            on = self._filters[name]
            mark = "✓" if on else "✗"
            parts.append(f"{key}:{label} {mark}")
        return "Filters: " + "  ".join(parts)

    def _update_filter_status(self) -> None:
        self.query_one("#filter_status", Static).update(self._filter_status_text())

    def _should_show(self, event: AgentEvent) -> bool:
        """Check whether an event passes the current filters."""
        if isinstance(event, LLMRequestEvent):
            return self._filters["llm_request"]
        if isinstance(event, LLMResponseEvent):
            return self._filters["llm_response"]
        if isinstance(event, ToolCallEvent):
            return self._filters["tool_call"]
        if isinstance(event, ToolResultEvent):
            return self._filters["tool_result"]
        # AgentStartEvent, AgentEndEvent, RateLimitEvent — always shown
        return True

    def _refresh_data(self) -> None:
        """Replay buffered events, group by agent, populate list."""
        bridge = self.app.bridge  # type: ignore[attr-defined]
        self._groups = _group_events_by_agent(bridge.activity_buffer)

        option_list = self.query_one("#agent_list", OptionList)
        option_list.clear_options()

        # "All Agents" as first entry
        option_list.add_option(Option("All Agents", id=ALL_AGENTS))
        for name in self._groups:
            option_list.add_option(Option(name, id=name))

        # Select "All Agents" by default
        option_list.highlighted = 0
        self._show_agent(ALL_AGENTS)

    on_show = _refresh_data
    on_screen_resume = _refresh_data

    def on_option_list_option_highlighted(
        self, event: OptionList.OptionHighlighted
    ) -> None:
        if event.option and event.option.id:
            self._show_agent(event.option.id)

    def _show_agent(self, agent_name: str) -> None:
        """Render events for the selected agent into the log panel."""
        log = self.query_one("#agent_log", LogStream)
        log.clear()

        if agent_name == ALL_AGENTS:
            bridge = self.app.bridge  # type: ignore[attr-defined]
            events = bridge.activity_buffer
        else:
            events = self._groups.get(agent_name, [])

        for ev in events:
            if self._should_show(ev):
                write_agent_event(log, ev)

    def _rerender(self) -> None:
        """Re-render the currently selected agent's events."""
        option_list = self.query_one("#agent_list", OptionList)
        highlighted = option_list.highlighted
        if highlighted is not None:
            selected_opt = option_list.get_option_at_index(highlighted)
            if selected_opt.id:
                self._show_agent(selected_opt.id)

    def action_toggle_filter(self, name: str) -> None:
        self._filters[name] = not self._filters[name]
        self._update_filter_status()
        self._rerender()

    def action_toggle_focus(self) -> None:
        focused = self.focused
        agent_list = self.query_one("#agent_list")
        agent_log = self.query_one("#agent_log")
        if focused is agent_list:
            agent_log.focus()
        else:
            agent_list.focus()

    def append_event(self, event: AgentEvent) -> None:
        """Live-update from incoming pipeline event."""
        if isinstance(event, AgentStartEvent):
            self._current_live_agent = event.agent

        agent = self._current_live_agent
        if not agent:
            return

        # Track in groups
        self._groups.setdefault(agent, []).append(event)

        # Add new agent to list if needed
        option_list = self.query_one("#agent_list", OptionList)
        known = {opt.id for opt in option_list._options}  # type: ignore[attr-defined]
        if agent not in known:
            option_list.add_option(Option(agent, id=agent))

        # Append to log if the selected view should include this event
        if self._should_show(event):
            highlighted = option_list.highlighted
            if highlighted is not None:
                selected_opt = option_list.get_option_at_index(highlighted)
                if selected_opt.id == ALL_AGENTS or selected_opt.id == agent:
                    log = self.query_one("#agent_log", LogStream)
                    write_agent_event(log, event)

        if isinstance(event, AgentEndEvent):
            self._current_live_agent = ""


def _group_events_by_agent(
    events: list[AgentEvent],
) -> dict[str, list[AgentEvent]]:
    """Group a flat event stream into per-agent buckets."""
    groups: dict[str, list[AgentEvent]] = {}
    current = ""
    for event in events:
        if isinstance(event, AgentStartEvent):
            current = event.agent
        if current:
            groups.setdefault(current, []).append(event)
        if isinstance(event, AgentEndEvent):
            current = ""
    return groups
