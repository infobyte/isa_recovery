"""Token history graph — cumulative token usage over pipeline iterations."""

from __future__ import annotations

from rich.text import Text
from textual.widgets import Static

from agents.token_ledger import TokenLedger


# 8-row block characters for sub-row vertical resolution
_BLOCKS = [" ", "\u2581", "\u2582", "\u2583", "\u2584", "\u2585", "\u2586", "\u2587", "\u2588"]


def _fmt(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


class TokenHistoryGraph(Static):
    """Bar chart of cumulative token usage per iteration (coverage-style).

    Each column = one iteration. Height = 4 rows × 8 block levels = 32 levels.
    """

    HEIGHT = 4
    MAX_WIDTH = 60

    def __init__(
        self,
        *,
        title: str = "Token history",
        unit_label: str = "iter",
        bar_style: str = "cyan",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._title = title
        self._unit_label = unit_label
        self._bar_style = bar_style
        self._text = Text(f"{title}: —")

    def render(self) -> Text:
        return self._text

    def _series(self, ledger: TokenLedger) -> list[tuple[str, int]]:
        """Return [(axis_label, cumulative_total)]. Override in subclasses."""
        return [(str(it), total) for it, total in ledger.cumulative_per_iteration()]

    def update_from_ledger(self, ledger: TokenLedger) -> None:
        series = self._series(ledger)
        if not series:
            self._text = Text(f"{self._title}: (no data yet)", style="dim")
            self.refresh()
            return

        # Trim to the most recent MAX_WIDTH entries
        series = series[-self.MAX_WIDTH:]
        max_total = max(total for _, total in series)
        if max_total <= 0:
            self._text = Text(f"{self._title}: (no data yet)", style="dim")
            self.refresh()
            return

        levels_per_row = len(_BLOCKS) - 1  # 8
        total_levels = self.HEIGHT * levels_per_row

        # Map each column to a level count in [0, total_levels]
        col_levels = [
            round(total / max_total * total_levels) for _, total in series
        ]

        text = Text()
        text.append(
            f"{self._title} (cumulative, peak {_fmt(max_total)}):\n",
            style="bold",
        )

        # Render from top row down
        for row in range(self.HEIGHT - 1, -1, -1):
            row_str = ""
            for levels in col_levels:
                remaining = levels - row * levels_per_row
                if remaining <= 0:
                    row_str += " "
                elif remaining >= levels_per_row:
                    row_str += _BLOCKS[-1]
                else:
                    row_str += _BLOCKS[remaining]
            text.append(row_str + "\n", style=self._bar_style)

        # Axis: first and last labels
        first_label, _ = series[0]
        last_label, last_total = series[-1]
        axis = f"{self._unit_label} {first_label}".ljust(len(col_levels) // 2)
        right = f"{self._unit_label} {last_label} · {_fmt(last_total)}".rjust(
            len(col_levels) - len(axis)
        )
        text.append(axis + right, style="dim")

        self._text = text
        self.refresh()


class SleighTokenHistoryGraph(TokenHistoryGraph):
    """Per-constructor cumulative token usage for SLEIGH generation."""

    def __init__(self, **kwargs) -> None:
        super().__init__(
            title="SLEIGH token history",
            unit_label="step",
            bar_style="magenta",
            **kwargs,
        )

    def _series(self, ledger: TokenLedger) -> list[tuple[str, int]]:
        # Use the step index as the axis label; the mnemonic could also work
        # but column widths stay tight with numeric labels.
        return [
            (str(step), total)
            for step, _label, total in ledger.sleigh_cumulative_history()
        ]
