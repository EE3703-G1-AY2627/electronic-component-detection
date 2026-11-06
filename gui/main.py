"""Launches the Electronic Component Detection GUI."""

import sys

# PyTorch must load before Qt: on Windows the other order can fail with a DLL error.
import torch  # noqa: F401
from PySide6.QtWidgets import QApplication

from app.ui.main_window import MainWindow
from app.ui.theme import stylesheet


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(stylesheet())
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
