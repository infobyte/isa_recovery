"""Statistics screen — per-agent, per-cluster, and per-instruction breakdowns.

Data sources:
  - Per-agent + per-cluster: TokenLedger (tokens + activity counters).
  - Per-instruction (SLEIGH): join ``state.instruction_results`` (from the
    SLEIGH checkpoint) with ``ledger.sleigh_history`` by mnemonic. Retry
    attempts are summed into their parent mnemonic.
"""

from __future__ import annotations

from dataclasses import asdict

from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, Static

from agents.token_ledger import ActivityCounters, TokenUsage, get_ledger


def _fmt(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def _base_label(label: str) -> str:
    """Strip the retry suffix produced by sleigh_generator so we can
    aggregate retries back into their parent mnemonic."""
    idx = label.find(" (retry")
    return label if idx < 0 else label[:idx]


class StatsScreen(Screen):
    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static("[bold]Per-agent (pipeline-wide)[/bold]", classes="stats_label")
        yield DataTable(id="agent_table", cursor_type="row", zebra_stripes=True)
        yield Static("[bold]Per-cluster[/bold]", classes="stats_label")
        yield DataTable(id="cluster_table", cursor_type="row", zebra_stripes=True)
        yield Static("[bold]Per-instruction (SLEIGH)[/bold]", classes="stats_label")
        yield DataTable(id="instruction_table", cursor_type="row", zebra_stripes=True)
        yield Footer()

    def on_mount(self) -> None:
        self._refresh()

    def on_screen_resume(self) -> None:
        self._refresh()

    def _refresh(self) -> None:
        ledger = get_ledger()
        self._populate_agent_table(ledger)
        self._populate_cluster_table(ledger)
        self._populate_instruction_table(ledger)

    # ── Panel 1: per-agent ──

    def _populate_agent_table(self, ledger) -> None:
        tbl = self.query_one("#agent_table", DataTable)
        tbl.clear(columns=True)
        tbl.add_columns(
            "Agent", "LLM", "Tools", "In", "Out", "Cache+", "Cache~", "Total",
        )
        tokens = ledger.totals_per_agent()
        # Include SLEIGH agent totals (totals_per_agent excludes the sleigh bucket)
        for agent, usage in ledger.sleigh.items():
            existing = tokens.setdefault(agent, TokenUsage())
            existing.add(usage)
        activity = ledger.activity_per_agent()
        agents = sorted(set(tokens) | set(activity))
        if not agents:
            tbl.add_row("(no data)", "-", "-", "-", "-", "-", "-", "-")
            return
        for agent in agents:
            usage = tokens.get(agent, TokenUsage())
            counts = activity.get(agent, ActivityCounters())
            tbl.add_row(
                agent,
                str(counts.llm_calls),
                str(counts.tool_calls),
                _fmt(usage.input_tokens),
                _fmt(usage.output_tokens),
                _fmt(usage.cache_creation_tokens),
                _fmt(usage.cache_read_tokens),
                _fmt(usage.total),
            )

    # ── Panel 2: per-cluster ──

    def _populate_cluster_table(self, ledger) -> None:
        tbl = self.query_one("#cluster_table", DataTable)
        tbl.clear(columns=True)
        tbl.add_columns(
            "Cluster", "Agents", "LLM", "Tools", "Total tokens", "Dominant",
        )
        tokens_per = ledger.totals_per_cluster()
        if not tokens_per:
            tbl.add_row("(no data)", "-", "-", "-", "-", "-")
            return
        for cid in sorted(tokens_per):
            usage = tokens_per[cid]
            per_agent_tokens = ledger.tokens_for_cluster(cid)
            per_agent_activity = ledger.activity_for_cluster(cid)
            agents = sorted(set(per_agent_tokens) | set(per_agent_activity))
            summed = ActivityCounters()
            for counts in per_agent_activity.values():
                summed.add(counts)
            if per_agent_tokens:
                dominant = max(
                    per_agent_tokens.items(), key=lambda kv: kv[1].total,
                )[0]
            else:
                dominant = "-"
            tbl.add_row(
                cid,
                ",".join(agents) if agents else "-",
                str(summed.llm_calls),
                str(summed.tool_calls),
                _fmt(usage.total),
                dominant,
            )

    # ── Panel 3: per-SLEIGH-instruction ──

    def _populate_instruction_table(self, ledger) -> None:
        tbl = self.query_one("#instruction_table", DataTable)
        tbl.clear(columns=True)
        tbl.add_columns(
            "Mnemonic", "Category", "Status", "Attempts", "In", "Out", "Total",
        )

        records = self._load_instruction_records()
        if not records:
            tbl.add_row("(no data)", "-", "-", "-", "-", "-", "-")
            return

        # Join sleigh_history (label-keyed, with retry entries) into per-mnemonic totals.
        tokens_by_mnem: dict[str, TokenUsage] = {}
        for entry in ledger.sleigh_history:
            label = entry.get("label", "")
            base = _base_label(label)
            usage_raw = entry.get("usage")
            if isinstance(usage_raw, TokenUsage):
                u = TokenUsage(**asdict(usage_raw))
            elif isinstance(usage_raw, dict):
                allowed = {
                    "input_tokens", "output_tokens",
                    "cache_creation_tokens", "cache_read_tokens",
                }
                u = TokenUsage(**{k: v for k, v in usage_raw.items() if k in allowed})
            else:
                u = TokenUsage()
            tokens_by_mnem.setdefault(base, TokenUsage()).add(u)

        for rec in records:
            mnem = rec.get("mnemonic", "?")
            usage = tokens_by_mnem.get(mnem, TokenUsage())
            status = rec.get("status", "?")
            tbl.add_row(
                mnem,
                rec.get("category", "?"),
                status,
                str(rec.get("attempts", 0)),
                _fmt(usage.input_tokens),
                _fmt(usage.output_tokens),
                _fmt(usage.total),
            )

    def _load_instruction_records(self) -> list[dict]:
        """Pull instruction_results out of the SLEIGH checkpoint section."""
        bridge = getattr(self.app, "bridge", None)
        cfg = getattr(bridge, "_pipeline_config", None) if bridge else None
        if cfg is None:
            return []
        from agents.checkpoint import load_sleigh_checkpoint

        sleigh = load_sleigh_checkpoint(cfg.logging.output_dir)
        if not sleigh:
            return []
        return sleigh.get("instruction_results") or []
