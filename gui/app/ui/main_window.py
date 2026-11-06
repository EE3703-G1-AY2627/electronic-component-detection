"""The main window: lays out the three panels and connects them to the background worker."""

from pathlib import Path

from PIL import Image
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import QHBoxLayout, QMainWindow, QScrollArea, QWidget

from app.core.catalog import MODELS
from app.core.preprocessing import load_photo
from app.core.results import DetectionRun
from app.ui import theme
from app.ui.icons import icon
from app.ui.widgets.control_panel import ControlPanel
from app.ui.widgets.image_stage import ImageStage
from app.ui.widgets.results_panel import ResultsPanel
from app.ui.worker import DetectionWorker

DEFAULT_SIZE = (1440, 900)


class MainWindow(QMainWindow):
    detection_requested = Signal(int, str, object)  # Request id, model key, photo

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Electronic Component Detection")
        self.setWindowIcon(icon("fiducial", theme.GOLD))
        self.resize(*DEFAULT_SIZE)

        self._photo: Image.Image | None = None
        self._run: DetectionRun | None = None
        self._request_id = 0  # Results of older requests are ignored, in case the user has moved on
        self._busy = False

        self.controls = ControlPanel()
        self.stage = ImageStage()
        self.results = ResultsPanel()

        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._scrollable(self.controls))
        layout.addWidget(self.stage, stretch=1)
        layout.addWidget(self.results)
        self.setCentralWidget(root)

        self.controls.image_chosen.connect(self.open_image)
        self.controls.model_changed.connect(self._on_model_changed)
        self.controls.confidence_changed.connect(self._show_results)
        self.controls.detect_requested.connect(self.detect)
        self.stage.hovered.connect(self.results.highlight)
        self.results.hovered.connect(self.stage.highlight)

        self._thread = QThread(self)
        self._worker = DetectionWorker()
        self._worker.moveToThread(self._thread)
        self.detection_requested.connect(self._worker.run)
        self._worker.loading.connect(self._on_loading)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._thread.start()

        self.setFocus()  # Otherwise the first control starts with a focus ring

    @staticmethod
    def _scrollable(panel: QWidget) -> QScrollArea:
        """Lets a tall panel scroll on a short screen, instead of forcing the window to be taller than it."""
        area = QScrollArea(widgetResizable=True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setFixedWidth(panel.width())
        area.setWidget(panel)
        return area

    def closeEvent(self, event) -> None:
        self._thread.quit()
        self._thread.wait()
        super().closeEvent(event)

    def open_image(self, path: str) -> None:
        try:
            photo = load_photo(path)
        except (OSError, Image.DecompressionBombError):
            self.controls.show_error(f"{Path(path).name} could not be opened. Choose a JPG or PNG image.")
            return
        self._photo = photo
        self._run = None
        self._request_id += 1  # A run still in progress is for the previous photo
        self._set_busy("")
        self.controls.show_error("")
        self.controls.show_file_name(Path(path).name)
        self.controls.set_detect_enabled(True)
        self.stage.set_photo(photo)
        self.results.clear()

    def detect(self) -> None:
        if self._photo is None:
            return
        self._run = None
        self._request_id += 1
        self.controls.show_error("")
        self.stage.set_detections([])
        self.results.clear()
        self._set_busy("Detecting...")
        self.detection_requested.emit(self._request_id, self.controls.model_key, self._photo)

    def _on_model_changed(self) -> None:
        # Boxes from one model must not stay on screen under another model's name.
        if self._run is not None or self._busy:
            self.detect()

    def _on_loading(self, model_name: str) -> None:
        self._set_busy(f"Loading {model_name}...")

    def _on_finished(self, request_id: int, run: DetectionRun) -> None:
        if request_id != self._request_id:
            return
        self._run = run
        self._set_busy("")
        self.results.show_run_details(MODELS[self.controls.model_key].name, run)
        self._show_results(animate=True)

    def _on_failed(self, request_id: int, message: str) -> None:
        if request_id == self._request_id:
            self._set_busy("")
            self.controls.show_error(message)

    def _show_results(self, animate: bool = False) -> None:
        """Applies the slider to the current run. Only detections above the threshold are kept, as in the report."""
        if self._run is None:
            return
        threshold = self.controls.confidence
        shown = [detection for detection in self._run.detections if detection.score > threshold]
        self.stage.set_detections(shown, animate)
        self.results.show_detections(shown, threshold)

    def _set_busy(self, busy_text: str) -> None:
        self._busy = bool(busy_text)
        self.controls.set_busy(busy_text)
        self.stage.set_busy(bool(busy_text))
