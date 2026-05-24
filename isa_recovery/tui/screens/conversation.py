"""Conversation screen — supervisor HITL chat."""

from __future__ import annotations

from agents.state import PipelineState
from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import Footer, Header, Input, Static

from tui.bridge import PipelineBridge
from tui.widgets.chat import ChatWidget


def _build_iteration_summary(state: PipelineState) -> str:
    """Build a human-readable summary of what happened this iteration.

    Used when the pipeline pauses before the supervisor (interrupt_before)
    so the user sees what the agents just did.
    """
    parts: list[str] = []
    iteration = state.get("iteration", 0)
    coverage = state.get("coverage", 0.0)
    cluster_id = state.get("current_cluster")

    parts.append(f"Iteration {iteration} — Coverage: {coverage:.1%}")

    if cluster_id:
        clusters = state.get("clusters", {})
        cluster = clusters.get(cluster_id)
        if cluster:
            parts.append(
                f"\nCluster: {cluster_id} "
                f"({cluster.member_count} members, {cluster.size}B)"
            )
            if cluster.members:
                parts.append(f"  Sample: {cluster.members[0].text}")

        # Text analysis
        ta = state.get("text_analyses", {}).get(f"ta_{cluster_id}")
        if ta:
            parts.append(f"\nText analysis: {ta.pattern}")
            if ta.description:
                parts.append(f"  {ta.description}")

        # Bit mapping
        bm = state.get("bit_mappings", {}).get(f"bm_{cluster_id}")
        if bm and bm.fields:
            field_strs = [
                f"{f.name}[{f.pos_start}:{f.pos_end}] {f.match_rate:.0%}"
                for f in bm.fields
            ]
            parts.append(f"\nBit mapping: {', '.join(field_strs)}")
            if bm.unmapped_placeholders:
                parts.append(f"  Unmapped: {', '.join(bm.unmapped_placeholders)}")

    # Recent agent logs for this iteration
    iter_logs = [l for l in state.get("agent_logs", []) if l.iteration == iteration]
    if iter_logs:
        parts.append("\nAgent activity:")
        for log in iter_logs:
            line = f"  {log.agent}: {log.output_summary}"
            if log.knowledge_changes:
                line += f" (KB: {', '.join(log.knowledge_changes)})"
            parts.append(line)

    # Cluster queue progress
    clusters = state.get("clusters", {})
    if clusters:
        from agents.models import ClusterStatus

        done = sum(1 for c in clusters.values() if c.status == ClusterStatus.DONE)
        total = len(clusters)
        parts.append(f"\nProgress: {done}/{total} clusters done")

    return "\n".join(parts)


class ConversationScreen(Screen):
    """Interactive conversation with the supervisor agent.

    Works in three contexts:
    - Auto-pushed on HITL pause (interrupt_before supervisor)
    - Auto-pushed on escalate (supervisor_decision == "escalate")
    - Manually opened by the user at any time
    """

    BINDINGS = [
        Binding("ctrl+r", "resume_no_changes", "Resume"),
        Binding("escape", "back_to_dashboard", "Dashboard"),
    ]

    def __init__(self, bridge: PipelineBridge, **kwargs) -> None:
        super().__init__(**kwargs)
        self._bridge = bridge

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static("", id="conv_status")
        yield ChatWidget(id="chat")
        yield Input(placeholder="Type a message to the supervisor...", id="chat_input")
        yield Footer()

    def on_mount(self) -> None:
        state = self._bridge.current_state
        iteration = state.get("iteration", 0)
        coverage = state.get("coverage", 0.0)
        decision = state.get("supervisor_decision", "")
        summaries = state.get("iteration_summaries", [])
        reasoning = summaries[-1].supervisor_reasoning if summaries else ""

        chat = self.query_one("#chat", ChatWidget)

        pipeline_status = self._bridge.pipeline_status

        if decision in ("escalate", "terminate") and reasoning:
            # Supervisor stopped the pipeline with reasoning
            label = "Escalated" if decision == "escalate" else "Terminated"
            self.query_one("#conv_status", Static).update(
                f"{label} at iteration {iteration} | Coverage: {coverage * 100:.1f}%"
            )
            chat.add_supervisor_message(
                f"Iteration {iteration} complete. Coverage: {coverage * 100:.1f}%.\n"
                f"Supervisor decision: {decision}\n"
                f"Reasoning: {reasoning}"
            )
        elif pipeline_status == "finished":
            # Pipeline completed (all clusters processed or other clean exit)
            self.query_one("#conv_status", Static).update(
                f"Pipeline Complete | Iteration {iteration} | Coverage: {coverage * 100:.1f}%"
            )
            summary = _build_iteration_summary(state)
            chat.add_supervisor_message(summary + "\n\nPipeline finished.")
        else:
            # Supervisor escalation pause or manual open
            if pipeline_status == "paused" and decision == "escalate":
                label = "Supervisor escalated — awaiting your input"
            elif pipeline_status == "paused":
                label = "Pipeline paused"
            else:
                label = "Supervisor Chat"
            self.query_one("#conv_status", Static).update(
                f"{label} | Iteration {iteration} | Coverage: {coverage * 100:.1f}%"
            )
            summary = _build_iteration_summary(state)
            chat.add_supervisor_message(summary)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if not event.value.strip():
            return
        chat = self.query_one("#chat", ChatWidget)
        chat.add_human_message(event.value)
        msg_text = event.value
        event.input.value = ""
        self._bridge.send_human_message(msg_text)

    def on_pipeline_bridge_supervisor_response(
        self, event: PipelineBridge.SupervisorResponse,
    ) -> None:
        """Display supervisor reply in the chat widget."""
        chat = self.query_one("#chat", ChatWidget)
        chat.add_supervisor_message(event.text)

    def action_resume_no_changes(self) -> None:
        """Resume pipeline without applying any changes."""
        self._bridge.resume_after_approval()
        self.app.pop_screen()

    def action_back_to_dashboard(self) -> None:
        """Return to dashboard without resuming pipeline."""
        self.app.pop_screen()
