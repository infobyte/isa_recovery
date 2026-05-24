"""ISA Recovery TUI application — main entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding

from agents.config import PipelineConfig
from agents.events import LLMCallCompletedEvent, RateLimitEvent
from tui.bridge import PipelineBridge
from tui.screens.agent_conversations import AgentConversationsScreen
from tui.screens.coverage import CoverageScreen
from tui.screens.dashboard import DashboardScreen
from tui.screens.isa_db import ISADBScreen
from tui.screens.knowledge import KnowledgeScreen
from tui.screens.stats import StatsScreen
from tui.screens.tokens import TokensScreen
from tui.screens.unknowns import UnknownsScreen

CSS_PATH = Path(__file__).parent / "app.tcss"


class ISARecoveryApp(App):
    """Terminal UI for the ISA Recovery pipeline."""

    TITLE = "ISA Recovery System"
    CSS_PATH = CSS_PATH

    BINDINGS = [
        Binding("q", "quit", "Quit", priority=True),
    ]

    def action_quit(self) -> None:  # type: ignore[override]
        """Ask the user to confirm before exiting.

        Overrides Textual's default ``action_quit`` (which calls
        ``self.exit()`` unconditionally) so 'q' cannot tear down the
        application by mistake. The app-level binding has
        ``priority=True``, which shadows the modal's own bindings, so
        we handle the "already showing the modal" case here by
        dismissing it (treated as cancel).
        """
        from tui.screens.quit_confirm import QuitConfirmScreen

        if isinstance(self.screen, QuitConfirmScreen):
            self.screen.dismiss(False)
            return

        def _handle(confirmed: bool | None) -> None:
            if confirmed:
                self.exit()

        self.push_screen(QuitConfirmScreen(), _handle)

    SCREENS = {
        "agent_conversations": AgentConversationsScreen,
        "knowledge": KnowledgeScreen,
        "isa_db": ISADBScreen,
        "unknowns": UnknownsScreen,
        "coverage": CoverageScreen,
        "tokens": TokensScreen,
        "stats": StatsScreen,
    }

    def __init__(
        self,
        graph: Any = None,
        config: dict | None = None,
        pipeline_config: PipelineConfig | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._graph = graph
        self._config = config or {"configurable": {"thread_id": "tui"}}
        self._pipeline_config = pipeline_config

    def compose(self) -> ComposeResult:
        yield PipelineBridge(
            graph=self._graph,
            config=self._config,
            pipeline_config=self._pipeline_config,
            id="bridge",
        )

    @property
    def bridge(self) -> PipelineBridge:
        return self.query_one("#bridge", PipelineBridge)

    def on_mount(self) -> None:
        self.push_screen(DashboardScreen())

        # Start pipeline if graph was provided
        if self._graph is not None:
            self.bridge.run_iteration()

    def on_pipeline_bridge_state_updated(
        self, message: PipelineBridge.StateUpdated
    ) -> None:
        """Refresh dashboard on every state update."""
        screen = self.screen
        if isinstance(screen, DashboardScreen):
            screen.refresh_state(message.state)

    def on_pipeline_bridge_pipeline_paused(
        self, message: PipelineBridge.PipelinePaused
    ) -> None:
        """Push conversation screen when pipeline pauses for HITL."""
        from tui.screens.conversation import ConversationScreen

        if not isinstance(self.screen, ConversationScreen):
            self.push_screen(ConversationScreen(self.bridge))

    def on_pipeline_bridge_pipeline_finished(
        self, message: PipelineBridge.PipelineFinished
    ) -> None:
        """Show completion notification; auto-push conversation on escalate."""
        from tui.screens.conversation import ConversationScreen

        screen = self.screen
        if isinstance(screen, DashboardScreen):
            screen.refresh_state(message.state)
            log_stream = screen.query_one("#recent_log")
            log_stream.append_text(  # type: ignore[attr-defined]
                f"Pipeline finished: {message.reason}", style="bold green"
            )

        # Supervisor stopped the pipeline — show the reasoning to the user
        if message.state.get("supervisor_decision") in ("escalate", "terminate"):
            if not isinstance(self.screen, ConversationScreen):
                self.push_screen(ConversationScreen(self.bridge))

    def on_pipeline_bridge_agent_activity_event(
        self, message: PipelineBridge.AgentActivityEvent
    ) -> None:
        """Forward agent events to AgentConversationsScreen if active; show rate limits on dashboard."""
        event = message.event
        screen = self.screen
        if isinstance(screen, AgentConversationsScreen):
            screen.append_event(event)
        elif isinstance(screen, ISADBScreen):
            screen.append_agent_event(event)
        # Refresh token panels whenever an LLM call completes
        if isinstance(event, LLMCallCompletedEvent):
            if isinstance(screen, DashboardScreen):
                screen.refresh_tokens()
            elif isinstance(screen, TokensScreen):
                screen._refresh()
        # Show rate limit cooldown on dashboard regardless of active screen
        if isinstance(event, RateLimitEvent) and isinstance(screen, DashboardScreen):
            log_stream = screen.query_one("#recent_log")
            log_stream.append_text(  # type: ignore[attr-defined]
                f"Rate limited — cooling down {event.wait_seconds}s "
                f"({event.attempt}/{event.max_attempts})",
                style="bold yellow",
            )

    def on_pipeline_bridge_supervisor_response(
        self, message: PipelineBridge.SupervisorResponse
    ) -> None:
        """Forward supervisor response to ConversationScreen if active."""
        from tui.screens.conversation import ConversationScreen

        screen = self.screen
        if isinstance(screen, ConversationScreen):
            screen.on_pipeline_bridge_supervisor_response(message)

    def on_pipeline_bridge_pipeline_status_changed(
        self, message: PipelineBridge.PipelineStatusChanged
    ) -> None:
        """Update pipeline status indicator on dashboard."""
        screen = self.screen
        if isinstance(screen, DashboardScreen):
            from tui.screens.dashboard import AgentStatusPanel

            screen.query_one("#agent_status", AgentStatusPanel).set_pipeline_status(
                message.status
            )

    def on_pipeline_bridge_pipeline_error(
        self, message: PipelineBridge.PipelineError
    ) -> None:
        """Show error on dashboard."""
        screen = self.screen
        if isinstance(screen, DashboardScreen):
            log_stream = screen.query_one("#recent_log")
            log_stream.append_text(  # type: ignore[attr-defined]
                f"Pipeline error: {message.error}", style="bold red"
            )

    def on_pipeline_bridge_sleigh_progress_event(
        self, message: PipelineBridge.SleighProgressEvent
    ) -> None:
        """Forward SLEIGH progress to ISA DB screen."""
        screen = self.screen
        if isinstance(screen, ISADBScreen):
            screen.on_sleigh_progress(
                tool_calls=message.tool_calls,
                llm_calls=message.llm_calls,
                compiles=message.compiles,
                status=message.status,
            )

    def on_pipeline_bridge_sleigh_finished(
        self, message: PipelineBridge.SleighFinished
    ) -> None:
        """Forward SLEIGH completion to ISA DB screen and dashboard."""
        screen = self.screen
        if isinstance(screen, ISADBScreen):
            screen.on_sleigh_finished(
                status=message.status,
                files=message.files,
                summary=message.summary,
                instruction_results=message.instruction_results,
                skeleton_ok=message.skeleton_ok,
            )
        elif isinstance(screen, DashboardScreen):
            log_stream = screen.query_one("#recent_log")
            log_stream.append_text(  # type: ignore[attr-defined]
                f"SLEIGH generation: {message.status}", style="bold green"
            )

    def on_pipeline_bridge_sleigh_error(
        self, message: PipelineBridge.SleighError
    ) -> None:
        """Forward SLEIGH error to ISA DB screen and dashboard."""
        screen = self.screen
        if isinstance(screen, ISADBScreen):
            screen.on_sleigh_error(message.error)
        elif isinstance(screen, DashboardScreen):
            log_stream = screen.query_one("#recent_log")
            log_stream.append_text(  # type: ignore[attr-defined]
                f"SLEIGH error: {message.error}", style="bold red"
            )

    def on_pipeline_bridge_sleigh_instruction_completed(
        self, message: PipelineBridge.SleighInstructionCompleted
    ) -> None:
        """Forward per-instruction completion to ISA DB screen for tree updates."""
        screen = self.screen
        if isinstance(screen, ISADBScreen):
            screen.on_sleigh_instruction_completed(message.record)

    def on_pipeline_bridge_plugin_export_finished(
        self, message: PipelineBridge.PluginExportFinished
    ) -> None:
        """Forward plugin export completion to ISA DB screen."""
        screen = self.screen
        if isinstance(screen, ISADBScreen):
            screen.on_plugin_export_finished(message.zip_path)

    def on_pipeline_bridge_plugin_export_error(
        self, message: PipelineBridge.PluginExportError
    ) -> None:
        """Forward plugin export error to ISA DB screen."""
        screen = self.screen
        if isinstance(screen, ISADBScreen):
            screen.on_plugin_export_error(message.error)


def main() -> None:
    """Launch the TUI without a pipeline (for testing UI layout)."""
    app = ISARecoveryApp()
    app.run()


if __name__ == "__main__":
    main()
