"""ISA database screen — SLEIGH generation + ISA translation."""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.screen import Screen
from textual.widgets import Footer, Header, RichLog, Static, Tree
from textual.widgets.tree import TreeNode

from agents.events import (
    AgentEndEvent,
    AgentStartEvent,
    LLMCallCompletedEvent,
    LLMRequestEvent,
    LLMResponseEvent,
    RateLimitEvent,
    ToolCallEvent,
    ToolResultEvent,
)


class MetricsBar(Static):
    """Single-line horizontal metrics display."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._status = "idle"
        self._tool_calls = 0
        self._llm_calls = 0
        self._compiles = False

    def _render_text(self) -> Text:
        text = Text()
        # Status
        text.append(" Status: ")
        if self._status == "running":
            text.append(self._status, style="bold green")
        elif self._status == "success":
            text.append(self._status, style="bold cyan")
        elif self._status in ("failed", "error"):
            text.append(self._status, style="bold red")
        elif self._status == "waiting":
            text.append("waiting for approval", style="bold yellow")
        elif self._status == "interrupted":
            text.append(self._status, style="bold yellow")
        else:
            text.append(self._status, style="dim")

        text.append("  |  ")

        # LLM calls
        text.append("LLM: ")
        text.append(str(self._llm_calls), style="bold")

        text.append("  |  ")

        # Tool calls
        text.append("Tools: ")
        text.append(str(self._tool_calls), style="bold")

        text.append("  |  ")

        # Compiles
        text.append("Compiles: ")
        if self._compiles:
            text.append("Yes", style="bold green")
        else:
            text.append("No", style="bold red")

        return text

    def render(self) -> Text:
        return self._render_text()

    def update_metrics(
        self,
        status: str | None = None,
        tool_calls: int | None = None,
        llm_calls: int | None = None,
        compiles: bool | None = None,
    ) -> None:
        if status is not None:
            self._status = status
        if tool_calls is not None:
            self._tool_calls = tool_calls
        if llm_calls is not None:
            self._llm_calls = llm_calls
        if compiles is not None:
            self._compiles = compiles
        self.refresh()


class InstructionTree(Tree[dict]):
    """Category → instruction tree. Each leaf shows the filled/failed mnemonic;
    expanding a leaf reveals the constructor line, p-code body, and attempts.

    Only constructors that have finished (filled or failed) are inserted —
    pending ones never appear.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__("Instructions", data=None, **kwargs)
        self.show_root = True
        self.root.expand()
        # category_name → TreeNode
        self._categories: dict[str, TreeNode[dict]] = {}
        # instruction_id → leaf TreeNode (dedupe live + checkpoint loads)
        self._leaves: dict[str, TreeNode[dict]] = {}

    def reset(self) -> None:
        self.clear()
        self.root.expand()
        self._categories.clear()
        self._leaves.clear()

    def rebuild_from(self, records: list[dict]) -> None:
        self.reset()
        for rec in records:
            self.add_instruction(rec)

    def add_instruction(self, rec: dict) -> None:
        """Insert a finished-instruction record. No-op if id already present."""
        instr_id = rec.get("id", "")
        if instr_id in self._leaves:
            return  # already inserted (resume/checkpoint overlap)

        category = rec.get("category") or "?"
        if category not in self._categories:
            cat_node = self.root.add(category, data=None, expand=False)
            self._categories[category] = cat_node
        cat_node = self._categories[category]

        mnem = rec.get("mnemonic") or "?"
        status = rec.get("status", "failed")
        attempts = rec.get("attempts", 0)

        label = Text()
        if status == "filled":
            label.append("✓ ", style="bold green")
        else:
            label.append("✗ ", style="bold red")
        label.append(mnem, style="bold")
        if attempts and attempts > 1:
            label.append(f"  ({attempts} attempts)", style="dim")

        leaf = cat_node.add(label, data=rec, expand=False)

        # Detail children — constructor line + p-code body
        constructor_line = (rec.get("constructor_line") or "").strip()
        if constructor_line:
            cl = Text()
            cl.append(constructor_line, style="cyan")
            leaf.add_leaf(cl, data=None)

        pcode = (rec.get("pcode") or "").strip()
        if pcode:
            for line in pcode.splitlines():
                pc = Text()
                pc.append(line, style="green")
                leaf.add_leaf(pc, data=None)
        elif status == "failed":
            msg = Text("(no p-code — left as unimpl)", style="dim red")
            leaf.add_leaf(msg, data=None)

        self._leaves[instr_id] = leaf


class ISADBScreen(Screen):
    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("g", "generate_sleigh", "Generate"),
        Binding("r", "resume_sleigh", "Resume"),
        Binding("x", "pause_sleigh", "Pause"),
        Binding("p", "export_plugin", "Export Plugin"),
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._generating = False
        self._spec_generated = False
        self._exporting = False
        self._resumable = False

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield MetricsBar(id="metrics_bar")
        yield Static(
            "Press [bold]g[/bold] to generate",
            id="db_summary",
        )
        with Horizontal(id="sleigh_main"):
            yield RichLog(
                id="sleigh_chat", wrap=True, max_lines=2000, markup=False,
            )
            yield InstructionTree(id="instruction_tree")
        yield Static("", id="step_info")
        yield Footer()

    def _refresh_data(self) -> None:
        if self._generating:
            return
        self._restore_from_checkpoint()

    on_show = _refresh_data
    on_screen_resume = _refresh_data

    def _restore_from_checkpoint(self) -> None:
        """Repopulate metrics + summary from the last saved SLEIGH state."""
        from agents.checkpoint import load_sleigh_checkpoint

        bridge = self.app.bridge  # type: ignore[attr-defined]
        cfg = getattr(bridge, "_pipeline_config", None)
        step_info = self.query_one("#step_info", Static)

        if cfg is None:
            step_info.update(
                "Ready — press [bold]g[/bold] to start SLEIGH generation"
            )
            return

        sleigh = load_sleigh_checkpoint(cfg.logging.output_dir)
        if not sleigh:
            step_info.update(
                "Ready — press [bold]g[/bold] to start SLEIGH generation"
            )
            return

        status = sleigh.get("status", "unknown")
        filled = sleigh.get("filled", 0)
        total = sleigh.get("total", 0)
        failed = sleigh.get("failed", 0)

        # "running" in the checkpoint means a previous run was interrupted —
        # the live run would have transitioned via SleighFinished. Don't let
        # the stale state impersonate an active run in the metrics bar.
        display_status = "interrupted" if status == "running" else status

        metrics = self.query_one("#metrics_bar", MetricsBar)
        metrics.update_metrics(
            status=display_status,
            tool_calls=sleigh.get("tool_calls", 0),
            llm_calls=sleigh.get("llm_calls", 0),
            compiles=bool(sleigh.get("compiles", False)),
        )

        # Export is allowed whenever a skeleton was produced — even if Phase 2
        # didn't complete. Users can ship a partial spec (Ghidra will
        # disassemble filled constructors and leave the rest as ``unimpl``).
        # Failed-skeleton runs still block export.
        self._spec_generated = (
            status in ("success", "paused", "cancelled", "failed")
            and bool(sleigh.get("skeleton_ok"))
        )
        # Resumable when interrupted mid-run with work left.
        self._resumable = (
            status in ("paused", "running", "cancelled")
            and total > 0 and (filled + failed) < total
        )

        # Rebuild the instruction tree from the saved per-constructor records.
        records = sleigh.get("instruction_results") or []
        tree = self.query_one("#instruction_tree", InstructionTree)
        tree.rebuild_from(records)

        if status == "success":
            hint = (
                f"Last run: filled {filled}/{total} · failed {failed} · "
                f"[bold green]success[/bold green] — press [bold]p[/bold] "
                f"to export Ghidra plugin, or [bold]g[/bold] to regenerate"
            )
        elif self._resumable:
            hint = (
                f"Paused at {filled + failed}/{total} (filled {filled}, "
                f"failed {failed}) — press [bold]r[/bold] to resume, "
                f"[bold]g[/bold] to regenerate from scratch"
            )
        else:
            hint = (
                f"Last run: {status} (filled {filled}/{total}) — "
                f"press [bold]g[/bold] to retry"
            )
        step_info.update(hint)

    def action_generate_sleigh(self) -> None:
        if self._generating:
            return
        self._generating = True
        self._resumable = False
        metrics = self.query_one("#metrics_bar", MetricsBar)
        metrics.update_metrics(status="running", tool_calls=0, llm_calls=0, compiles=False)
        log = self.query_one("#sleigh_chat", RichLog)
        log.clear()
        text = Text()
        text.append("Starting SLEIGH generation...", style="bold")
        log.write(text)
        self.query_one("#step_info", Static).update("")
        self.query_one("#instruction_tree", InstructionTree).reset()
        self.app.bridge.run_sleigh_generation(resume=False)

    def action_resume_sleigh(self) -> None:
        if self._generating:
            return
        log = self.query_one("#sleigh_chat", RichLog)
        if not self._resumable:
            msg = Text()
            msg.append(
                "Nothing to resume — press g to generate from scratch.",
                style="yellow",
            )
            log.write(msg)
            return
        self._generating = True
        metrics = self.query_one("#metrics_bar", MetricsBar)
        metrics.update_metrics(status="running")
        log.clear()
        text = Text()
        text.append("Resuming SLEIGH generation...", style="bold")
        log.write(text)
        self.query_one("#step_info", Static).update("")
        # Keep the tree populated from the checkpoint — new live records will
        # append, and `add_instruction` is idempotent by instruction id.
        self.app.bridge.run_sleigh_generation(resume=True)

    def action_pause_sleigh(self) -> None:
        if not self._generating:
            return
        log = self.query_one("#sleigh_chat", RichLog)
        msg = Text()
        msg.append(
            "Pause requested — finishing current constructor, "
            "then saving checkpoint...",
            style="bold yellow",
        )
        log.write(msg)
        self.app.bridge.cancel_sleigh()

    def append_agent_event(self, event) -> None:
        """Show agent activity events in the chat log."""
        if not self._generating:
            return
        log = self.query_one("#sleigh_chat", RichLog)

        if isinstance(event, AgentStartEvent):
            text = Text()
            text.append(f"\n▶ {event.agent} started", style="bold cyan")
            log.write(text)

        elif isinstance(event, AgentEndEvent):
            text = Text()
            text.append(f"\n◀ {event.agent} finished", style="bold cyan")
            log.write(text)

        elif isinstance(event, LLMCallCompletedEvent):
            text = Text()
            text.append("  ◉ LLM call", style="bold magenta")
            text.append(
                f" · in={event.input_tokens} out={event.output_tokens}"
                f" cache_r={event.cache_read_tokens} cache_w={event.cache_creation_tokens}",
                style="dim",
            )
            log.write(text)
            if event.response:
                preview = Text()
                preview.append(f"    {event.response[:300]}", style="dim")
                log.write(preview)

        elif isinstance(event, RateLimitEvent):
            text = Text()
            text.append(
                f"  ⏱ Rate limited — waiting {event.wait_seconds}s "
                f"({event.attempt}/{event.max_attempts})",
                style="bold yellow",
            )
            log.write(text)

        elif isinstance(event, LLMRequestEvent):
            text = Text()
            text.append(
                f"\n▶ LLM call #{event.step}",
                style="bold cyan",
            )
            text.append(f" ({event.message_count} messages)", style="dim")
            log.write(text)

        elif isinstance(event, LLMResponseEvent):
            text = Text()
            if event.is_final:
                text.append("◀ Final response", style="bold green")
            else:
                text.append(
                    f"◀ Response ({event.tool_call_count} tool calls)",
                    style="bold magenta",
                )
            log.write(text)

            if event.text_preview:
                preview = Text()
                preview.append(event.text_preview, style="dim")
                log.write(preview)

        elif isinstance(event, ToolCallEvent):
            text = Text()
            text.append("  → ", style="blue")
            text.append(event.tool_name, style="bold blue")
            log.write(text)

            if event.args_preview:
                args = Text()
                args.append(f"    {event.args_preview[:300]}", style="dim blue")
                log.write(args)

        elif isinstance(event, ToolResultEvent):
            text = Text()
            if event.is_error:
                text.append(f"  ← {event.tool_name}: ", style="red")
                if event.result_preview:
                    text.append(event.result_preview[:300], style="red")
            else:
                text.append(f"  ← {event.tool_name}: ", style="green")
                if event.result_preview:
                    text.append(event.result_preview[:300], style="dim green")
            log.write(text)

    def on_sleigh_progress(
        self, tool_calls: int, llm_calls: int, compiles: bool, status: str,
    ) -> None:
        """Update metrics bar from bridge event."""
        metrics = self.query_one("#metrics_bar", MetricsBar)
        metrics.update_metrics(
            status=status,
            tool_calls=tool_calls,
            llm_calls=llm_calls,
            compiles=compiles,
        )

    def on_sleigh_instruction_completed(self, record: dict) -> None:
        """Append a finished constructor to the tree (called from app.py)."""
        self.query_one("#instruction_tree", InstructionTree).add_instruction(record)

    def on_sleigh_finished(
        self,
        status: str,
        files: list[str],
        summary: str,
        instruction_results: list[dict] | None = None,
        skeleton_ok: bool = False,
    ) -> None:
        """Update display on completion."""
        self._generating = False
        # Partial-export policy: any terminal state with a compiling skeleton
        # is exportable. A failed skeleton still blocks (Ghidra can't install
        # a spec that doesn't compile).
        self._spec_generated = (
            status in ("success", "paused", "cancelled", "failed")
            and bool(skeleton_ok)
        )
        # Paused runs are resumable — the dashboard should offer `r` next.
        self._resumable = status == "paused"

        # Final authoritative rebuild from the state's full results list.
        # Live SleighInstructionCompleted messages may have been dropped on a
        # shutdown race — this guarantees the tree matches the checkpoint.
        if instruction_results is not None:
            tree = self.query_one("#instruction_tree", InstructionTree)
            tree.rebuild_from(instruction_results)

        metrics = self.query_one("#metrics_bar", MetricsBar)
        metrics.update_metrics(status=status)

        log = self.query_one("#sleigh_chat", RichLog)
        text = Text()
        text.append(f"\n{'═' * 60}\n", style="bold")
        if status == "success":
            style = "bold green"
        elif status == "paused":
            style = "bold yellow"
        else:
            style = "bold red"
        text.append(f"Generation finished: {status}\n", style=style)
        text.append(f"Files: {', '.join(files)}", style="dim")
        log.write(text)

        if summary:
            summary_text = Text()
            summary_text.append(summary[:500], style="dim")
            log.write(summary_text)

        if self._spec_generated:
            hint = (
                "[bold]Done[/bold] — success · press [bold]p[/bold] to export "
                "Ghidra plugin"
            )
        elif self._resumable:
            hint = (
                "[bold]Paused[/bold] — press [bold]r[/bold] to resume, "
                "[bold]g[/bold] to regenerate from scratch"
            )
        else:
            hint = f"[bold]Done[/bold] — {status}"
        self.query_one("#step_info", Static).update(hint)

    def action_export_plugin(self) -> None:
        log = self.query_one("#sleigh_chat", RichLog)
        if self._generating or self._exporting:
            return

        # Self-heal the cold-start case: a prior run completed and wrote a
        # compiling skeleton to disk, but `_spec_generated` hasn't been set in
        # this fresh process yet. Fall back to the checkpoint's `skeleton_ok`
        # flag rather than the bare presence of files — `_write_output` runs
        # even on skeleton-fail, so just seeing `.slaspec` on disk isn't
        # sufficient.
        from agents.checkpoint import load_sleigh_checkpoint

        bridge = self.app.bridge  # type: ignore[attr-defined]
        cfg = getattr(bridge, "_pipeline_config", None)
        sleigh = load_sleigh_checkpoint(cfg.logging.output_dir) if cfg else None
        disk_skeleton_ok = bool(sleigh and sleigh.get("skeleton_ok"))

        if not (self._spec_generated or disk_skeleton_ok):
            msg = Text()
            msg.append(
                "Plugin export unavailable — generate a spec first (press g).",
                style="yellow",
            )
            log.write(msg)
            return

        # Warn when exporting a partial spec — Ghidra will disassemble filled
        # constructors but treat unimpl ones as no-op p-code.
        if sleigh and sleigh.get("status") != "success":
            filled = sleigh.get("filled", 0)
            total = sleigh.get("total", 0)
            failed = sleigh.get("failed", 0)
            warn = Text()
            warn.append(
                f"Exporting partial spec — {filled}/{total} filled, "
                f"{failed} unimpl. Ghidra will disassemble but not emulate "
                f"unimpl instructions.",
                style="bold yellow",
            )
            log.write(warn)

        self._exporting = True
        msg = Text()
        msg.append("Packaging Ghidra extension...", style="bold cyan")
        log.write(msg)
        self.app.bridge.export_ghidra_plugin()

    def on_plugin_export_finished(self, zip_path: str) -> None:
        self._exporting = False
        log = self.query_one("#sleigh_chat", RichLog)
        msg = Text()
        msg.append(f"\nGhidra plugin ready: {zip_path}\n", style="bold green")
        msg.append("Install via File → Install Extensions → '+' in Ghidra.", style="dim")
        log.write(msg)
        self.query_one("#step_info", Static).update(
            f"[bold green]Plugin exported[/bold green] → {zip_path}"
        )

    def on_plugin_export_error(self, error: str) -> None:
        self._exporting = False
        log = self.query_one("#sleigh_chat", RichLog)
        msg = Text()
        msg.append(f"\nPlugin export failed: {error}", style="bold red")
        log.write(msg)

    def on_sleigh_error(self, error: str) -> None:
        """Show error."""
        self._generating = False

        metrics = self.query_one("#metrics_bar", MetricsBar)
        metrics.update_metrics(status="error")

        log = self.query_one("#sleigh_chat", RichLog)
        text = Text()
        text.append(f"Error: {error}", style="bold red")
        log.write(text)

        self.query_one("#step_info", Static).update(
            "[bold red]Error[/bold red]"
        )
