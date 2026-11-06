"""Small building blocks shared by the panels."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

RAIL_MARGIN = 20
RAIL_SPACING = 14


def text(content: str = "", role: str = "body") -> QLabel:
    """A label styled by its role in the stylesheet."""
    label = QLabel(content)
    label.setProperty("role", role)
    return label


def section_title(content: str) -> QLabel:
    """A small heading set like silkscreen: capitals with open spacing."""
    label = text(content.upper(), "section")
    font = label.font()
    font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.2)
    label.setFont(font)
    return label


def trace() -> QFrame:
    """A one-pixel divider."""
    line = QFrame(objectName="trace")
    line.setFixedHeight(1)
    return line


def button(content: str = "", object_name: str = "") -> QPushButton:
    """A button that takes focus from the keyboard only, so its focus ring doesn't stay on after a click."""
    widget = QPushButton(content, objectName=object_name)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    widget.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    return widget


class Stepper(QWidget):
    """A whole number between 0 and `maximum`, changed with minus and plus buttons."""
    changed = Signal()

    def __init__(self, value: int, maximum: int, name: str):
        super().__init__()
        self.value = value
        self._maximum = maximum
        self._label = text(str(value), "step")
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setFixedWidth(26)

        minus, plus = button("-", "step"), button("+", "step")
        minus.setAccessibleName(f"Decrease {name}")
        plus.setAccessibleName(f"Increase {name}")
        minus.clicked.connect(lambda: self.set_value(self.value - 1))
        plus.clicked.connect(lambda: self.set_value(self.value + 1))

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        for part in (minus, self._label, plus):
            layout.addWidget(part)

    def set_value(self, value: int) -> None:
        self.value = max(0, min(value, self._maximum))
        self._label.setText(str(self.value))
        self.changed.emit()


def set_state(widget: QLabel, **properties) -> None:
    """Changes dynamic properties and makes the stylesheet apply them again."""
    for name, value in properties.items():
        widget.setProperty(name, value)
    widget.style().polish(widget)
