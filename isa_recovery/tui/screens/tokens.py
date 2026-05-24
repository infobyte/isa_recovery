"""Tokens screen — per-agent breakdown + cumulative history graph."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import Footer, Header

from agents.token_ledger import get_ledger
from tui.widgets.token_history_graph import SleighTokenHistoryGraph, TokenHistoryGraph
from tui.widgets.token_metrics import TokenMetricsPanel


class TokensScreen(Screen):
    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield TokenMetricsPanel(id="tokens_metrics")
        yield TokenHistoryGraph(id="tokens_history")
        yield SleighTokenHistoryGraph(id="tokens_sleigh_history")
        yield Footer()

    def _refresh(self) -> None:
        ledger = get_ledger()
        self.query_one("#tokens_metrics", TokenMetricsPanel).update_from_ledger(ledger)
        self.query_one("#tokens_history", TokenHistoryGraph).update_from_ledger(ledger)
        self.query_one(
            "#tokens_sleigh_history", SleighTokenHistoryGraph,
        ).update_from_ledger(ledger)

    on_show = _refresh
    on_screen_resume = _refresh
