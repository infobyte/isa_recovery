"""Coverage bar widget — Unicode progress bar with delta indicator."""

from __future__ import annotations

from textual.reactive import reactive
from textual.widgets import Static


class CoverageBar(Static):
    """Renders a coverage progress bar like: Coverage: 42.3% (+1.2%) ████████░░░░░░░"""

    coverage: reactive[float] = reactive(0.0)
    delta: reactive[float] = reactive(0.0)

    BAR_WIDTH = 30

    def render(self) -> str:
        pct = self.coverage * 100
        filled = int(self.coverage * self.BAR_WIDTH)
        bar = "\u2588" * filled + "\u2591" * (self.BAR_WIDTH - filled)
        delta_str = f" (+{self.delta * 100:.1f}%)" if self.delta > 0 else ""
        return f"Coverage: {pct:.1f}%{delta_str} {bar}"
