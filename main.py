"""PySide6 desktop application entrypoint for Moroccan Dance AI."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from core import APP_NAME
from ui.main_window import MainWindow
from ui.theme import apply_theme


def create_application(argv: list[str] | None = None) -> tuple[QApplication, MainWindow]:
    """Initialize the QApplication, dark studio theme, and MainWindow."""
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    apply_theme(app)

    workspace_root = Path(__file__).resolve().parent
    window = MainWindow(workspace_root=workspace_root)
    window.setWindowTitle(APP_NAME)
    return app, window


def main() -> int:
    """Launch the Moroccan Dance AI desktop application."""
    app, window = create_application(sys.argv)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
