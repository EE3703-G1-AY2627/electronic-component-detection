"""The left rail: choose a photo, a model and a confidence threshold, then run detection."""

from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from app.core.catalog import MAX_CONFIDENCE, MIN_CONFIDENCE, MODELS
from app.ui import theme
from app.ui.icons import icon
from app.ui.widgets.parts import RAIL_MARGIN, RAIL_SPACING, button, section_title, set_state, text, trace

RAIL_WIDTH = 320
IMAGE_FILTER = "Images (*.jpg *.jpeg *.png *.bmp *.webp)"
SAMPLES_DIR = Path(__file__).resolve().parents[3] / "samples"
DETECT_TEXT = "  Detect components"  # The leading spaces separate the text from the icon
THRESHOLD_HINTS = {
    "Detection": "Highest validation F1-score in the report",
    "Counting": "Lowest validation count error in the report",
}


class ControlPanel(QFrame):
    image_chosen = Signal(str)
    model_changed = Signal()
    confidence_changed = Signal()
    detect_requested = Signal()

    def __init__(self):
        super().__init__(objectName="rail")
        self.setFixedWidth(RAIL_WIDTH)
        self.model_key = next(iter(MODELS))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(RAIL_MARGIN, RAIL_MARGIN, RAIL_MARGIN, RAIL_MARGIN)
        layout.setSpacing(RAIL_SPACING)
        layout.addLayout(self._build_title())
        layout.addWidget(trace())
        layout.addLayout(self._build_photo_section())
        layout.addLayout(self._build_model_section())
        layout.addLayout(self._build_confidence_section())
        layout.addWidget(self._build_detect_button())
        self._error = text(role="error")
        self._error.setWordWrap(True)
        self._error.hide()
        layout.addWidget(self._error)
        layout.addStretch()
        layout.addWidget(trace())
        layout.addLayout(self._build_datasheet())

        self.select_model(self.model_key)

    @property
    def confidence(self) -> float:
        return self._slider.value() / 100

    def _build_title(self) -> QHBoxLayout:
        mark = QLabel()
        mark.setPixmap(icon("fiducial", theme.GOLD).pixmap(QSize(26, 26)))
        mark.setAlignment(Qt.AlignmentFlag.AlignTop)

        title = text("Electronic Component Detection", "title")
        title.setWordWrap(True)
        words = QVBoxLayout()
        words.setSpacing(4)
        words.addWidget(title)
        words.addWidget(text("EE3703 Project Group 1", "caption"))

        row = QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(mark, alignment=Qt.AlignmentFlag.AlignTop)
        row.addLayout(words, stretch=1)
        return row

    def _build_photo_section(self) -> QVBoxLayout:
        upload = button("  Upload image")
        upload.setIcon(icon("upload", theme.SILK))
        upload.setIconSize(QSize(18, 18))
        upload.setShortcut("Ctrl+O")
        upload.setToolTip("Ctrl+O")
        upload.clicked.connect(self._choose_image)

        self._file_name = text("No photo selected", "caption")
        section = QVBoxLayout()
        section.setSpacing(8)
        section.addWidget(section_title("Photo"))
        section.addWidget(upload)
        section.addWidget(self._file_name)
        return section

    def _build_model_section(self) -> QVBoxLayout:
        segments = QWidget(objectName="segments")
        segments.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        row = QHBoxLayout(segments)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(3)

        self._model_buttons = QButtonGroup(self, exclusive=True)
        for info in MODELS.values():
            segment = button(info.name, "segment")
            segment.setCheckable(True)
            segment.clicked.connect(lambda _, key=info.key: self._on_model_clicked(key))
            self._model_buttons.addButton(segment)
            row.addWidget(segment)

        self._architecture = text(role="caption")
        section = QVBoxLayout()
        section.setSpacing(8)
        section.addWidget(section_title("Model"))
        section.addWidget(segments)
        section.addWidget(self._architecture)
        return section

    def _build_confidence_section(self) -> QVBoxLayout:
        self._confidence_value = text(role="value")
        header = QHBoxLayout()
        header.addWidget(section_title("Confidence"))
        header.addStretch()
        header.addWidget(self._confidence_value)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(round(MIN_CONFIDENCE * 100), round(MAX_CONFIDENCE * 100))
        self._slider.setAccessibleName("Confidence threshold")
        self._slider.setCursor(Qt.CursorShape.PointingHandCursor)
        self._slider.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._slider.valueChanged.connect(self._on_confidence_changed)

        # One button per report threshold. Only those of the selected model are shown.
        self._threshold_buttons = []
        presets = QHBoxLayout()
        presets.setSpacing(6)
        for info in MODELS.values():
            for name, value in info.thresholds.items():
                preset = button(f"{name} {value:.2f}", "chip")
                preset.setToolTip(THRESHOLD_HINTS[name])
                preset.clicked.connect(lambda _, value=value: self._slider.setValue(round(value * 100)))
                self._threshold_buttons.append((info.key, preset))
                presets.addWidget(preset)
        presets.addStretch()

        section = QVBoxLayout()
        section.setSpacing(8)
        section.addLayout(header)
        section.addWidget(self._slider)
        section.addLayout(presets)
        return section

    def _build_detect_button(self) -> QWidget:
        self._detect = button(DETECT_TEXT, "primary")
        self._detect.setIcon(icon("detect", theme.ON_GOLD, disabled_colour=theme.SILK_FAINT))
        self._detect.setIconSize(QSize(20, 20))
        self._detect.setShortcut("Ctrl+Return")
        self._detect.setToolTip("Ctrl+Enter")
        self._detect.setEnabled(False)
        self._detect.clicked.connect(self.detect_requested)
        return self._detect

    def _build_datasheet(self) -> QVBoxLayout:
        """The report's test-set results for both models, with the selected model's column lit."""
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(5)
        grid.setColumnStretch(0, 1)

        metrics = list(next(iter(MODELS.values())).report)
        for row, metric in enumerate(metrics, start=1):
            grid.addWidget(text(metric, "caption"), row, 0)

        self._datasheet_columns = {}
        for column, info in enumerate(MODELS.values(), start=1):
            cells = [text(info.name, "data")] + [text(info.report[metric], "data") for metric in metrics]
            for row, cell in enumerate(cells):
                grid.addWidget(cell, row, column, Qt.AlignmentFlag.AlignRight)
            self._datasheet_columns[info.key] = cells

        section = QVBoxLayout()
        section.setSpacing(10)
        section.addWidget(section_title("Report results"))
        section.addLayout(grid)
        section.addWidget(text("50 original test images, T4 GPU", "caption"))
        return section

    def _choose_image(self) -> None:
        start_dir = str(SAMPLES_DIR) if SAMPLES_DIR.is_dir() else ""
        path, _ = QFileDialog.getOpenFileName(self, "Upload image", start_dir, IMAGE_FILTER)
        if path:
            self.image_chosen.emit(path)

    def _on_model_clicked(self, key: str) -> None:
        if key != self.model_key:
            self.select_model(key)
            self.model_changed.emit()

    def select_model(self, key: str) -> None:
        """Shows a model's details and moves the slider to its detection threshold from the report."""
        self.model_key = key
        info = MODELS[key]
        for segment, candidate in zip(self._model_buttons.buttons(), MODELS):
            segment.setChecked(candidate == key)
        self._architecture.setText(info.architecture)
        for owner, preset in self._threshold_buttons:
            preset.setVisible(owner == key)
        for owner, cells in self._datasheet_columns.items():
            for cell in cells:
                set_state(cell, active=owner == key)
        self._slider.setValue(round(next(iter(info.thresholds.values())) * 100))
        self._on_confidence_changed(self._slider.value())

    def _on_confidence_changed(self, value: int) -> None:
        self._confidence_value.setText(f"{value / 100:.2f}")
        self.confidence_changed.emit()

    def show_file_name(self, name: str) -> None:
        self._file_name.setText(self._file_name.fontMetrics().elidedText(name, Qt.TextElideMode.ElideMiddle, RAIL_WIDTH - 2 * RAIL_MARGIN))
        self._file_name.setToolTip(name)

    def show_error(self, message: str) -> None:
        self._error.setText(message)
        self._error.setVisible(bool(message))

    def set_detect_enabled(self, enabled: bool) -> None:
        self._detect.setEnabled(enabled)

    def set_busy(self, busy_text: str) -> None:
        """Shows progress on the Detect button. An empty text returns it to normal."""
        self._detect.setText(f"  {busy_text}" if busy_text else DETECT_TEXT)
        self._detect.setEnabled(not busy_text)
