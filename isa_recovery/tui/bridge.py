"""Pipeline bridge — runs the LangGraph pipeline in a worker thread and
posts Textual messages back to the UI on state transitions."""

from __future__ import annotations

import logging
from typing import Any

from textual.message import Message
from textual import work
from textual.widget import Widget

from agents.checkpoint import save_checkpoint
from agents.config import PipelineConfig
from agents.events import AgentEvent, EventMultiplexer, agent_event_callback
from agents.graph import set_priority_source
from agents.logging_config import AgentConversationLogger
from agents.state import PipelineState

logger = logging.getLogger(__name__)


# Keys whose LangGraph reducer is merge_dicts ({**current, **new})
_MERGE_DICT_KEYS = frozenset({"clusters", "text_analyses", "bit_mappings", "knowledge"})
# Keys whose LangGraph reducer is append_logs (current + new)
_APPEND_LIST_KEYS = frozenset({"agent_logs", "error_log"})


def _merge_state(current: dict, partial: dict) -> dict:
    """Mirror LangGraph reducers for the bridge's local state copy."""
    result = dict(current)
    for key, value in partial.items():
        if key in _MERGE_DICT_KEYS and key in result:
            result[key] = {**result[key], **value}
        elif key in _APPEND_LIST_KEYS and key in result:
            result[key] = result[key] + value
        else:
            result[key] = value
    return result


class PipelineBridge(Widget):
    """Hidden widget that owns the graph lifecycle and communicates via messages."""

    DEFAULT_CSS = "PipelineBridge { display: none; }"

    class StateUpdated(Message):
        """Fired after each graph node completes."""

        def __init__(self, state: PipelineState) -> None:
            super().__init__()
            self.state = state

    class PipelinePaused(Message):
        """Fired when the graph hits interrupt_before (HITL pause)."""

        def __init__(self, state: PipelineState) -> None:
            super().__init__()
            self.state = state

    class PipelineFinished(Message):
        """Fired when the graph terminates normally."""

        def __init__(self, state: PipelineState, reason: str = "") -> None:
            super().__init__()
            self.state = state
            self.reason = reason

    class PipelineError(Message):
        """Fired on unhandled pipeline errors."""

        def __init__(self, error: Exception) -> None:
            super().__init__()
            self.error = error

    class SupervisorResponse(Message):
        """Fired when the supervisor replies to a human message."""

        def __init__(self, text: str, tool_calls: list[dict] | None = None) -> None:
            super().__init__()
            self.text = text
            self.tool_calls = tool_calls or []

    class AgentActivityEvent(Message):
        """Fired for each agent event (LLM call, tool call, etc.)."""

        def __init__(self, event: AgentEvent) -> None:
            super().__init__()
            self.event = event

    class PipelineStatusChanged(Message):
        """Fired when the pipeline lifecycle status changes."""

        def __init__(self, status: str) -> None:
            super().__init__()
            self.status = status

    class SleighProgressEvent(Message):
        """Fired after each SLEIGH tool invocation."""

        def __init__(self, tool_calls: int, llm_calls: int, compiles: bool, status: str) -> None:
            super().__init__()
            self.tool_calls = tool_calls
            self.llm_calls = llm_calls
            self.compiles = compiles
            self.status = status

    class SleighFinished(Message):
        """Fired when SLEIGH generation completes."""

        def __init__(
            self,
            status: str,
            spec_text: str,
            files: list[str],
            summary: str,
            instruction_results: list[dict] | None = None,
            skeleton_ok: bool = False,
        ) -> None:
            super().__init__()
            self.status = status
            self.spec_text = spec_text
            self.files = files
            self.summary = summary
            # Full per-instruction outcome list — screen uses this to
            # rebuild the tree at completion.
            self.instruction_results = instruction_results or []
            # True iff the skeleton spec compiled. Partial-spec export is
            # allowed only when this holds — a broken skeleton can't install.
            self.skeleton_ok = skeleton_ok

    class SleighInstructionCompleted(Message):
        """Fired after each SLEIGH constructor finishes (filled or failed)."""

        def __init__(self, record: dict) -> None:
            super().__init__()
            self.record = record

    class SleighError(Message):
        """Fired on SLEIGH generation error."""

        def __init__(self, error: str) -> None:
            super().__init__()
            self.error = error

    class PluginExportFinished(Message):
        """Fired when the Ghidra plugin zip has been written."""

        def __init__(self, zip_path: str) -> None:
            super().__init__()
            self.zip_path = zip_path

    class PluginExportError(Message):
        """Fired when Ghidra plugin export fails."""

        def __init__(self, error: str) -> None:
            super().__init__()
            self.error = error

    def __init__(
        self,
        graph: Any,
        config: dict,
        *,
        pipeline_config: PipelineConfig | None = None,
        name: str | None = None,
        id: str | None = None,
    ) -> None:
        super().__init__(name=name, id=id)
        self.graph = graph
        self.graph_config = config
        self._pipeline_config = pipeline_config
        self._state: PipelineState = {}  # type: ignore[assignment]
        self._started = False  # True after first stream call
        self._cancel_requested = False
        # Independent flag so a SLEIGH pause doesn't affect a pipeline cancel
        # and vice versa. The two never run concurrently today, but we keep
        # them separate so future overlap doesn't surprise us.
        self._sleigh_cancel_requested = False
        self.pipeline_status: str = "idle"
        self.activity_buffer: list[AgentEvent] = []

        # Register live priority source so select_cluster_node reads
        # directly from bridge state (graph.update_state doesn't work
        # during a running stream).
        set_priority_source(lambda: set(self._state.get("priority_clusters", set())))

    @property
    def current_state(self) -> PipelineState:
        return self._state

    def _make_event_callback(self) -> object:
        """Create a callback that buffers events and posts them to the TUI.

        Multiplexes with AgentConversationLogger when pipeline_config is available.
        """
        def _on_event(event: AgentEvent) -> None:
            self.activity_buffer.append(event)
            self.app.call_from_thread(
                self.post_message, self.AgentActivityEvent(event)
            )

        if self._pipeline_config is not None:
            conv_logger = AgentConversationLogger(self._pipeline_config.logging.output_dir)
            return EventMultiplexer(_on_event, conv_logger)
        return _on_event

    def _set_status(self, status: str, *, from_thread: bool = False) -> None:
        self.pipeline_status = status
        msg = self.PipelineStatusChanged(status)
        if from_thread:
            self.app.call_from_thread(self.post_message, msg)
        else:
            self.post_message(msg)

    def cancel_pipeline(self) -> None:
        """Request the running pipeline to stop at the next node boundary."""
        self._cancel_requested = True

    def cancel_sleigh(self) -> None:
        """Request SLEIGH generation to pause at the next constructor boundary.

        Soft cancel — checked between constructors in ``run_sleigh_generation``.
        The in-flight LLM call finishes before the loop exits.
        """
        self._sleigh_cancel_requested = True

    @work(thread=True)
    def run_iteration(self, *, input_val: dict | None = None) -> None:
        """Stream one pass of the graph. Posts messages back via call_from_thread."""
        self._cancel_requested = False
        self._set_status("running", from_thread=True)
        token = agent_event_callback.set(self._make_event_callback())
        try:
            # First call needs {} (LangGraph rejects None for __start__).
            # Subsequent calls need None to resume from interrupt_before.
            if input_val is not None:
                actual_input = input_val
            elif not self._started:
                actual_input = {}
                self._started = True
            else:
                actual_input = None  # resume from interrupt

            stream = self.graph.stream(
                actual_input,
                self.graph_config, stream_mode="updates"
            )
            for update in stream:
                if self._cancel_requested:
                    logger.info("Pipeline cancelled by user")
                    self._set_status("interrupted", from_thread=True)
                    return
                if not isinstance(update, dict):
                    continue
                for _node, partial in update.items():
                    if _node == "__interrupt__":
                        continue  # LangGraph interrupt metadata, not state
                    if not isinstance(partial, dict):
                        logger.warning("Node %s returned %s, expected dict", _node, type(partial).__name__)
                        continue
                    self._state = _merge_state(self._state, partial)  # type: ignore[assignment]
                    if _node == "supervisor" and self._pipeline_config is not None:
                        save_checkpoint(self._state, self._pipeline_config.logging.output_dir)
                    self.app.call_from_thread(
                        self.post_message, self.StateUpdated(self._state)
                    )

            if self._cancel_requested:
                self._set_status("interrupted", from_thread=True)
                return

            # After stream exhausts: check why it stopped
            decision = self._state.get("supervisor_decision", "")
            if decision == "escalate":
                # Paused at escalate_gate — supervisor needs human input
                self._set_status("paused", from_thread=True)
                self.app.call_from_thread(
                    self.post_message, self.PipelinePaused(self._state)
                )
            elif decision == "terminate":
                self._set_status("finished", from_thread=True)
                summaries = self._state.get("iteration_summaries", [])
                reason = summaries[-1].supervisor_reasoning if summaries else ""
                self.app.call_from_thread(
                    self.post_message, self.PipelineFinished(self._state, reason)
                )
            else:
                # Queue exhausted or pipeline completed without explicit decision
                self._set_status("finished", from_thread=True)
                self.app.call_from_thread(
                    self.post_message,
                    self.PipelineFinished(self._state, "All clusters processed"),
                )
        except Exception as exc:
            if self._cancel_requested:
                self._set_status("interrupted", from_thread=True)
                return  # Suppress errors from cancelled pipeline
            self._set_status("error", from_thread=True)
            logger.exception("Pipeline error")
            self.app.call_from_thread(
                self.post_message, self.PipelineError(exc)
            )
        finally:
            agent_event_callback.reset(token)

    def resume_after_approval(self, partial_update: dict | None = None) -> None:
        """Apply optional state update, then resume the graph."""
        if partial_update:
            self.graph.update_state(self.graph_config, partial_update)
            self._state = _merge_state(self._state, partial_update)  # type: ignore[assignment]
        self.run_iteration(input_val=None)

    @work(thread=True)
    def run_sleigh_generation(self, resume: bool = False) -> None:
        """Run SLEIGH generation in a worker thread. Posts progress messages.

        Args:
            resume: If True, rebuild a ``SleighGenerationState`` from the
                unified checkpoint's ``sleigh`` section and pass it to the
                generator so already-filled/failed constructors are skipped.
        """
        # Guard call_from_thread posts — if the app is shutting down, these
        # can raise various errors depending on the Textual version.
        _PostError = (RuntimeError, LookupError)

        if self._pipeline_config is None:
            try:
                self.app.call_from_thread(
                    self.post_message, self.SleighError("Pipeline config not available.")
                )
            except _PostError:
                pass
            return

        import os
        from agents.checkpoint import load_checkpoint, reconstruct_v4_knowledge
        from agents.sleigh_generator import (
            SleighGenerationState,
            run_sleigh_generation as _run_sleigh,
        )

        output_dir = self._pipeline_config.logging.output_dir
        cp = load_checkpoint(output_dir)
        if cp is not None:
            from agents.token_ledger import get_ledger
            get_ledger().load(cp.get("token_usage") or {})
        if cp is None:
            try:
                self.app.call_from_thread(
                    self.post_message, self.SleighError("No checkpoint found. Run pipeline first.")
                )
            except _PostError:
                pass
            return

        raw_kb = cp.get("knowledge", {})
        if not raw_kb:
            try:
                self.app.call_from_thread(
                    self.post_message, self.SleighError("Checkpoint has no knowledge entries.")
                )
            except _PostError:
                pass
            return

        # Reconstruct resume_state from checkpoint if requested.
        resume_state: SleighGenerationState | None = None
        if resume:
            saved = cp.get("sleigh") or {}
            if not saved:
                try:
                    self.app.call_from_thread(
                        self.post_message,
                        self.SleighError("No SLEIGH state to resume from."),
                    )
                except _PostError:
                    pass
                return
            # Only known fields — extra keys in the checkpoint are ignored.
            known = {f for f in SleighGenerationState.__dataclass_fields__}
            resume_state = SleighGenerationState(**{
                k: v for k, v in saved.items() if k in known
            })

        knowledge = reconstruct_v4_knowledge(raw_kb)
        sleigh_output = os.path.join(output_dir, "sleigh")

        def _progress(state):
            try:
                self.app.call_from_thread(
                    self.post_message,
                    self.SleighProgressEvent(
                        tool_calls=state.tool_calls,
                        llm_calls=state.llm_calls,
                        compiles=state.compiles,
                        status=state.status,
                    ),
                )
            except _PostError:
                pass

        def _instruction_done(record: dict):
            try:
                self.app.call_from_thread(
                    self.post_message,
                    self.SleighInstructionCompleted(record),
                )
            except _PostError:
                pass

        # Fresh run: clear the pause flag so a stale request from a prior run
        # doesn't immediately abort this one.
        self._sleigh_cancel_requested = False

        def _cancel():
            return self._sleigh_cancel_requested

        token = agent_event_callback.set(self._make_event_callback())
        try:
            spec_text, state = _run_sleigh(
                knowledge=knowledge,
                config=self._pipeline_config,
                output_dir=sleigh_output,
                progress_callback=_progress,
                cancel_check=_cancel,
                resume_state=resume_state,
                on_instruction_done=_instruction_done,
            )
            try:
                self.app.call_from_thread(
                    self.post_message,
                    self.SleighFinished(
                        status=state.status,
                        spec_text=spec_text,
                        files=list(state.files_written.keys()),
                        summary=state.agent_summary[:500] if state.agent_summary else "",
                        instruction_results=list(state.instruction_results),
                        skeleton_ok=bool(state.skeleton_ok),
                    ),
                )
            except _PostError:
                pass
        except Exception as exc:
            logger.exception("SLEIGH generation error")
            try:
                self.app.call_from_thread(
                    self.post_message, self.SleighError(str(exc))
                )
            except _PostError:
                pass
        finally:
            agent_event_callback.reset(token)

    @work(thread=True)
    def export_ghidra_plugin(self) -> None:
        """Bundle the generated SLEIGH spec into a Ghidra extension zip."""
        _PostError = (RuntimeError, LookupError)

        if self._pipeline_config is None:
            try:
                self.app.call_from_thread(
                    self.post_message,
                    self.PluginExportError("Pipeline config not available."),
                )
            except _PostError:
                pass
            return

        import os
        from agents.ghidra_plugin import package_plugin

        output_dir = self._pipeline_config.logging.output_dir
        sleigh_dir = os.path.join(output_dir, "sleigh")
        plugin_dir = os.path.join(output_dir, "ghidra_plugin")
        proc_name = self._pipeline_config.project.name or "recovered"

        try:
            zip_path = package_plugin(sleigh_dir, plugin_dir, proc_name)
        except Exception as exc:
            logger.exception("Ghidra plugin export failed")
            try:
                self.app.call_from_thread(
                    self.post_message, self.PluginExportError(str(exc))
                )
            except _PostError:
                pass
            return

        try:
            self.app.call_from_thread(
                self.post_message, self.PluginExportFinished(str(zip_path))
            )
        except _PostError:
            pass

    @work(thread=True)
    def send_human_message(self, text: str) -> None:
        """Send a human message to the supervisor and post the response."""
        if self._pipeline_config is None:
            self.app.call_from_thread(
                self.post_message,
                self.SupervisorResponse("Pipeline config not available."),
            )
            return

        token = agent_event_callback.set(self._make_event_callback())
        try:
            from agents.base import invoke_agent_loop, load_prompt
            from agents.supervisor import _build_context
            from agents.tools import make_supervisor_tools

            prompt = load_prompt("supervisor")
            context = _build_context(self._state)
            context += f"\n\n## Human Input\n{text}"

            # Build tools with current cluster if available
            cluster_id = self._state.get("current_cluster")
            clusters = self._state.get("clusters", {})
            knowledge = self._state.get("knowledge", {})
            cluster = clusters.get(cluster_id) if cluster_id else None
            tools = make_supervisor_tools(cluster, knowledge) if cluster else []

            response_text, tool_log = invoke_agent_loop(
                prompt, context, tools, self._pipeline_config,
            )

            self.app.call_from_thread(
                self.post_message,
                self.SupervisorResponse(response_text, tool_log),
            )
        except Exception as exc:
            logger.exception("send_human_message failed")
            self.app.call_from_thread(
                self.post_message,
                self.SupervisorResponse(f"Error: {exc}"),
            )
        finally:
            agent_event_callback.reset(token)
