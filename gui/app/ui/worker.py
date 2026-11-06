"""Runs detection on a background thread, so the window stays responsive."""

from PIL import Image
from PySide6.QtCore import QObject, Signal, Slot

from app.core.catalog import MODELS
from app.core.detector import Detector


class DetectionWorker(QObject):
    loading = Signal(str)  # Model name, while its checkpoint loads
    finished = Signal(int, object)  # Request id, DetectionRun
    failed = Signal(int, str)  # Request id, error message

    def __init__(self):
        super().__init__()
        self._detectors: dict[str, Detector] = {}  # Loaded once, then reused

    @Slot(int, str, object)
    def run(self, request_id: int, model_key: str, photo: Image.Image) -> None:
        # An uncaught error would be lost on this thread, so every failure is reported to the window.
        try:
            if model_key not in self._detectors:
                self.loading.emit(MODELS[model_key].name)
                self._detectors[model_key] = Detector(MODELS[model_key])
            self.finished.emit(request_id, self._detectors[model_key].detect(photo))
        except Exception as error:
            self.failed.emit(request_id, str(error))
