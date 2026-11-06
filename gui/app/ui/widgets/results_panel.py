"""The right rail: the count of each class against the lab list, and every detection."""

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.catalog import CLASS_NAMES, EXAMPLE_LAB_LIST
from app.core.results import Detection, DetectionRun, count_components, designators, inventory_status
from app.ui import theme
from app.ui.widgets.parts import RAIL_MARGIN, RAIL_SPACING, Stepper, section_title, set_state, text, trace

RAIL_WIDTH = 340
SWATCH_SIZE = 12
ROW_HEIGHT = 32
MAX_REQUIRED = 99
EMPTY_LIST_TEXT = "Boxes found in the photo are listed here."
EMPTY_RUN_TEXT = "Inference time appears here after a run."


def _swatch(label: str) -> QWidget:
    swatch = QWidget()
    swatch.setFixedSize(SWATCH_SIZE, SWATCH_SIZE)
    swatch.setStyleSheet(f"background: {theme.CLASS_COLOURS[label]}; border-radius: 2px;")
    return swatch


class DetectionList(QListWidget):
    """A list that also reports when the cursor leaves it."""
    left = Signal()

    def leaveEvent(self, event) -> None:
        self.left.emit()
        super().leaveEvent(event)


class ResultsPanel(QFrame):
    hovered = Signal(int)  # Index of the detection under the cursor, or -1

    def __init__(self):
        super().__init__(objectName="rail")
        self.setFixedWidth(RAIL_WIDTH)
        self._counts: dict[str, int] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(RAIL_MARGIN, RAIL_MARGIN, RAIL_MARGIN, RAIL_MARGIN)
        layout.setSpacing(RAIL_SPACING)
        layout.addLayout(self._build_inventory())
        layout.addWidget(trace())
        layout.addLayout(self._build_detection_list(), stretch=1)
        layout.addWidget(trace())
        self._run_details = text(EMPTY_RUN_TEXT, "caption")
        self._run_details.setWordWrap(True)
        layout.addWidget(self._run_details)

    def _build_inventory(self) -> QVBoxLayout:
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(4, 1)
        grid.addWidget(text("Found", "caption"), 0, 2, Qt.AlignmentFlag.AlignRight)
        grid.addWidget(text("Need", "caption"), 0, 3, Qt.AlignmentFlag.AlignCenter)

        self._found, self._required, self._status = {}, {}, {}
        for row, name in enumerate(CLASS_NAMES, start=1):
            self._found[name] = text(role="count")
            self._found[name].setAlignment(Qt.AlignmentFlag.AlignRight)
            self._required[name] = Stepper(EXAMPLE_LAB_LIST[name], MAX_REQUIRED, f"required number of {name}s")
            self._required[name].changed.connect(self._update_status)
            self._status[name] = text(role="caption")
            grid.addWidget(_swatch(name), row, 0)
            grid.addWidget(text(name), row, 1)
            grid.addWidget(self._found[name], row, 2)
            grid.addWidget(self._required[name], row, 3)
            grid.addWidget(self._status[name], row, 4, Qt.AlignmentFlag.AlignRight)

        hint = text("Example lab list. Set Need to match your lab sheet.", "caption")
        hint.setWordWrap(True)
        section = QVBoxLayout()
        section.setSpacing(10)
        section.addWidget(section_title("Inventory check"))
        section.addLayout(grid)
        section.addWidget(hint)
        return section

    def _build_detection_list(self) -> QVBoxLayout:
        self._list_title = section_title("Detections")
        self._empty = text(EMPTY_LIST_TEXT, "caption")
        self._empty.setWordWrap(True)

        self._list = DetectionList()
        self._list.setMouseTracking(True)
        self._list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list.itemEntered.connect(lambda item: self.hovered.emit(self._list.row(item)))
        self._list.left.connect(lambda: self.hovered.emit(-1))

        section = QVBoxLayout()
        section.setSpacing(8)
        section.addWidget(self._list_title)
        section.addWidget(self._empty)
        section.addWidget(self._list, stretch=1)
        return section

    def show_detections(self, detections: list[Detection], threshold: float) -> None:
        self._counts = count_components(detections)
        for name, count in self._counts.items():
            self._found[name].setText(str(count))
        self._update_status()

        self._list.clear()
        for detection, designator in zip(detections, designators(detections)):
            item = QListWidgetItem(self._list)
            item.setSizeHint(QSize(0, ROW_HEIGHT))
            self._list.setItemWidget(item, self._build_row(detection, designator))
        self._list_title.setText(f"DETECTIONS ({len(detections)})")
        self._empty.setText(f"Nothing above confidence {threshold:.2f}. Lower the slider to see weaker detections.")
        self._empty.setVisible(not detections)

    def show_run_details(self, model_name: str, run: DetectionRun) -> None:
        self._run_details.setText(f"{model_name}: {run.inference_ms:.1f} ms on {run.device}")

    def clear(self) -> None:
        self._counts = None
        for name in CLASS_NAMES:
            self._found[name].clear()
        self._update_status()
        self._list.clear()
        self._list_title.setText("DETECTIONS")
        self._empty.setText(EMPTY_LIST_TEXT)
        self._empty.show()
        self._run_details.setText(EMPTY_RUN_TEXT)

    def highlight(self, index: int) -> None:
        self._list.setCurrentRow(index)
        if index >= 0:
            self._list.scrollToItem(self._list.item(index))

    def _update_status(self) -> None:
        for name in CLASS_NAMES:
            status = "" if self._counts is None else inventory_status(self._counts[name], self._required[name].value)
            self._status[name].setText(status)
            set_state(self._status[name], role="caption" if status == "OK" else "error")

    @staticmethod
    def _build_row(detection: Detection, designator: str) -> QWidget:
        row = QWidget()
        # The list handles hovering, so mouse events must pass through the row.
        row.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(8, 0, 8, 0)
        layout.setSpacing(10)
        layout.addWidget(_swatch(detection.label))
        designator_label = text(designator, "data")
        designator_label.setFixedWidth(30)
        layout.addWidget(designator_label)
        layout.addWidget(text(detection.label), stretch=1)
        score = text(f"{detection.score:.2f}", "data")
        score.setProperty("active", True)
        layout.addWidget(score)
        return row
