"""Modal confirmation dialog for quitting the TUI."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Container
from textual.screen import ModalScreen
from textual.widgets import Static


class QuitConfirmScreen(ModalScreen[bool]):
    """Ask the user to confirm before exiting the application.

    Dismissed with ``True`` if the user confirms the quit, ``False`` if
    they cancel. Caller is responsible for calling ``app.exit()`` on
    ``True``.
    """

    # Note: 'q' is handled at the app level (priority binding) — pressing
    # 'q' while this modal is open triggers the app's action_quit, which
    # explicitly dismisses this modal as a cancel.
    BINDINGS = [
        ("y,Y,enter", "confirm", "Yes"),
        ("n,N,escape", "cancel", "No"),
    ]

    def compose(self) -> ComposeResult:
        with Container(id="quit_dialog"):
            yield Static("Quit ISA Recovery?", id="quit_question")
            yield Static("[y] Yes    [n] No", id="quit_hints")

    def action_confirm(self) -> None:
        self.dismiss(True)

    def action_cancel(self) -> None:
        self.dismiss(False)
