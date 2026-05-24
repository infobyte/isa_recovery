"""Token metrics panel — total + per-agent breakdown of LLM token usage."""

from __future__ import annotations

from rich.text import Text
from textual.widgets import Static

from agents.token_ledger import TokenLedger


def _fmt(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


class TokenMetricsPanel(Static):
    """Shows grand total + (optional) per-agent token breakdown."""

    def __init__(self, *, compact: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)
        self._compact = compact
        self._text = Text("Tokens: —")

    def render(self) -> Text:
        return self._text

    def update_from_ledger(self, ledger: TokenLedger) -> None:
        grand = ledger.grand_total()
        per_agent = ledger.totals_per_agent()
        sleigh = ledger.sleigh_total()

        text = Text()
        text.append("Tokens: ", style="bold")
        text.append(_fmt(grand.total), style="bold cyan")
        text.append(
            f"  (in {_fmt(grand.input_tokens)} / out {_fmt(grand.output_tokens)}"
            f" / cache+{_fmt(grand.cache_creation_tokens)}"
            f" / cache~{_fmt(grand.cache_read_tokens)})",
            style="dim",
        )

        if not self._compact and per_agent:
            text.append("\nPer agent:", style="bold")
            for agent in sorted(per_agent.keys()):
                usage = per_agent[agent]
                text.append(f"\n  {agent}: ", style="dim")
                text.append(_fmt(usage.total), style="bold")
                text.append(
                    f" (in {_fmt(usage.input_tokens)} / out {_fmt(usage.output_tokens)})",
                    style="dim",
                )

        if not self._compact and sleigh.total:
            text.append("\nSLEIGH: ", style="bold magenta")
            text.append(_fmt(sleigh.total), style="bold")
            text.append(
                f" (in {_fmt(sleigh.input_tokens)} / out {_fmt(sleigh.output_tokens)})",
                style="dim",
            )

        self._text = text
        self.refresh()
