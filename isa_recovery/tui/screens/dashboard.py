"""Dashboard screen — root screen, always on stack."""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.screen import Screen
from textual.widgets import Footer, Header, Static

from agents.models import ClusterStatus, KnowledgeCategory
from agents.token_ledger import get_ledger
from tui.widgets.coverage_bar import CoverageBar
from tui.widgets.log_stream import LogStream
from tui.widgets.token_metrics import TokenMetricsPanel


class KBSummaryPanel(Static):
    def render(self) -> str:
        return self._content

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._content = "Knowledge Base: --"

    def update_from_state(self, state: dict) -> None:
        kb = state.get("knowledge", {})
        if not kb:
            self._content = "Knowledge Base: empty"
        else:
            by_status: dict[str, int] = {}
            by_cat: dict[str, int] = {}
            total_conf = 0.0
            for entry in kb.values():
                by_status[entry.status] = by_status.get(entry.status, 0) + 1
                cat = entry.category.value if hasattr(entry.category, "value") else str(entry.category)
                by_cat[cat] = by_cat.get(cat, 0) + 1
                total_conf += entry.confidence
            avg_conf = total_conf / len(kb)
            self._content = (
                f"Knowledge Base: {len(kb)} entries\n"
                f"  Confirmed: {by_status.get('confirmed', 0)} | "
                f"Hypothesis: {by_status.get('hypothesis', 0)} | "
                f"Rejected: {by_status.get('rejected', 0)}\n"
                f"  Avg confidence: {avg_conf:.2f}"
            )
        self.refresh()


class ClusterProgressPanel(Static):
    def render(self) -> str:
        return self._content

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._content = "Clusters: --"

    def update_from_state(self, state: dict) -> None:
        clusters = state.get("clusters", {})
        if not clusters:
            self._content = "Clusters: none"
        else:
            by_status: dict[str, int] = {}
            for c in clusters.values():
                s = c.status.value if hasattr(c.status, "value") else str(c.status)
                by_status[s] = by_status.get(s, 0) + 1
            total = len(clusters)
            done = by_status.get("done", 0)
            self._content = (
                f"Clusters: {done}/{total} done\n"
                f"  Pending: {by_status.get('pending', 0)} | "
                f"Text: {by_status.get('text_done', 0)} | "
                f"Bits: {by_status.get('bits_done', 0)}"
            )
        self.refresh()


class PipelineInfoPanel(Static):
    def render(self) -> str:
        return self._content

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._content = "Pipeline: --"

    def update_from_state(self, state: dict) -> None:
        current = state.get("current_cluster")
        coverage = state.get("coverage", 0.0)
        self._content = (
            f"Coverage: {coverage:.1%}\n"
            f"  Current: {current or 'none'}"
        )
        self.refresh()


class AgentStatusPanel(Static):
    def render(self) -> Text:
        return self._text

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._pipeline_status = "idle"
        self._state: dict = {}
        self._text = Text("Pipeline: idle | Iteration: 0")

    def set_pipeline_status(self, status: str) -> None:
        self._pipeline_status = status
        self._rebuild()

    def update_from_state(self, state: dict) -> None:
        self._state = state
        self._rebuild()

    def _rebuild(self) -> None:
        state = self._state
        iteration = state.get("iteration", 0)
        decision = state.get("supervisor_decision", "")

        status = self._pipeline_status
        if status in ("paused", "interrupted"):
            status_label = "WAITING FOR INPUT (press s)"
            style = "bold yellow"
        elif status == "running":
            status_label = "running"
            style = "bold green"
        elif status == "finished":
            status_label = "finished"
            style = "bold cyan"
        elif status == "error":
            status_label = "error"
            style = "bold red"
        else:
            status_label = "idle"
            style = "dim"

        text = Text()
        text.append("Pipeline: ")
        text.append(status_label, style=style)
        text.append(f" | Iteration: {iteration}")
        if decision:
            text.append(f" | Decision: {decision}")
        current = state.get("current_cluster")
        if current:
            text.append(f" | Cluster: {current}", style="dim")
        self._text = text
        self.refresh()


class DashboardScreen(Screen):
    BINDINGS = [
        Binding("a", "open_agents", "Agents"),
        Binding("s", "open_supervisor", "Supervisor"),
        Binding("k", "open_knowledge", "Knowledge"),
        # User-facing label is "Spec"; underlying identifiers (action,
        # screen id "isa_db", class ISADBScreen, file tui/screens/isa_db.py)
        # still use the historical name — rename those together later.
        Binding("i", "open_isa_db", "Spec"),
        Binding("u", "open_unknowns", "Clusters"),
        Binding("h", "open_coverage", "Coverage"),
        Binding("t", "open_tokens", "Tokens"),
        Binding("x", "open_stats", "Stats"),
        Binding("p", "pause_pipeline", "Pause"),
    ]

    def action_open_agents(self) -> None:
        self.app.push_screen("agent_conversations")

    def action_open_supervisor(self) -> None:
        from tui.screens.conversation import ConversationScreen

        bridge = self.app.bridge  # type: ignore[attr-defined]
        bridge.cancel_pipeline()
        self.app.push_screen(ConversationScreen(bridge))

    def action_open_knowledge(self) -> None:
        self.app.push_screen("knowledge")

    def action_open_isa_db(self) -> None:
        self.app.push_screen("isa_db")

    def action_open_unknowns(self) -> None:
        self.app.push_screen("unknowns")

    def action_open_coverage(self) -> None:
        self.app.push_screen("coverage")

    def action_open_tokens(self) -> None:
        self.app.push_screen("tokens")

    def action_open_stats(self) -> None:
        self.app.push_screen("stats")

    def action_pause_pipeline(self) -> None:
        bridge = self.app.bridge  # type: ignore[attr-defined]
        if bridge.pipeline_status == "running":
            bridge.cancel_pipeline()
            self.query_one("#agent_status", AgentStatusPanel).set_pipeline_status(
                "interrupted"
            )

    def compose(self) -> ComposeResult:
        yield Header()
        yield CoverageBar(id="coverage_bar")
        yield Horizontal(
            KBSummaryPanel(id="kb_summary", classes="panel"),
            ClusterProgressPanel(id="cluster_progress", classes="panel"),
            PipelineInfoPanel(id="pipeline_info", classes="panel"),
        )
        yield AgentStatusPanel(id="agent_status")
        yield TokenMetricsPanel(id="token_metrics", compact=True)
        yield LogStream(id="recent_log")
        yield Footer()

    def on_mount(self) -> None:
        self._last_log_count = 0
        # Render restored ledger data immediately — otherwise the graph sits
        # empty until the first StateUpdated/LLMCallCompleted event, which
        # never arrives when inspecting a completed/idle run.
        self.refresh_tokens()

    def refresh_tokens(self) -> None:
        """Update the compact token metrics panel from the ledger."""
        ledger = get_ledger()
        self.query_one("#token_metrics", TokenMetricsPanel).update_from_ledger(ledger)

    def on_screen_resume(self) -> None:
        """Sync pipeline status when returning to the dashboard."""
        bridge = self.app.bridge  # type: ignore[attr-defined]
        self.query_one("#agent_status", AgentStatusPanel).set_pipeline_status(
            bridge.pipeline_status
        )
        self.refresh_tokens()

    def refresh_state(self, state: dict) -> None:
        """Update all dashboard panels from pipeline state."""
        bar = self.query_one("#coverage_bar", CoverageBar)
        coverage = state.get("coverage", 0.0)
        # Compute delta from iteration summaries
        summaries = state.get("iteration_summaries", [])
        if summaries:
            bar.delta = summaries[-1].coverage_delta
        else:
            bar.delta = 0.0
        bar.coverage = coverage

        self.query_one("#kb_summary", KBSummaryPanel).update_from_state(state)
        self.query_one("#cluster_progress", ClusterProgressPanel).update_from_state(state)
        self.query_one("#pipeline_info", PipelineInfoPanel).update_from_state(state)
        self.query_one("#agent_status", AgentStatusPanel).update_from_state(state)
        self.refresh_tokens()

        # Append only new log entries to the recent activity stream
        log_stream = self.query_one("#recent_log", LogStream)
        logs = state.get("agent_logs", [])
        new_logs = logs[self._last_log_count:]
        for entry in new_logs:
            log_stream.append_log(entry)
        self._last_log_count = len(logs)
