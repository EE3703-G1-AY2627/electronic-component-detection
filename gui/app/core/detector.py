"""Loads a trained detector and runs it on one photo, following the report's inference protocol."""

import time

import numpy as np
import torch
from PIL import Image

from app.core.catalog import CLASS_NAMES, MIN_CONFIDENCE, ModelInfo
from app.core.preprocessing import letterbox
from app.core.results import Detection, DetectionRun
from app.models.faster_rcnn import FasterRCNN
from app.models.yolov8_resnet50 import YOLOv8ResNet50

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
WARMUP_PASSES = 10 if DEVICE.type == "cuda" else 1  # 10 is the report's number. A CPU has no setup to warm up.

# The setting used in the report's notebooks, suited to a fixed input size.
torch.backends.cudnn.benchmark = True

# Both models keep everything above the slider's minimum, so moving the slider only has to filter the results.
# This matches the report, which predicts once and then applies each threshold to the detections.
BUILDERS = {
    "yolo": lambda: YOLOv8ResNet50(num_classes=len(CLASS_NAMES), pretrained_backbone=False, conf_threshold=MIN_CONFIDENCE),
    "frcnn": lambda: FasterRCNN(num_classes=len(CLASS_NAMES) + 1, pretrained=False, score_threshold=MIN_CONFIDENCE),
}

# The YOLO checkpoint also stores its hyperparameters as NumPy numbers. Allowing just these types lets
# weights_only=True load it, so opening a checkpoint can never run code hidden inside the file.
CHECKPOINT_SAFE_TYPES = [np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType]


def wait_for_gpu() -> None:
    """GPU calls return before the GPU has finished, so the timer must wait for it."""
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


class Detector:
    def __init__(self, info: ModelInfo):
        if not info.checkpoint.exists():
            raise FileNotFoundError(f"{info.checkpoint.name} not found. Copy it into gui/checkpoints, as described in gui/README.md.")

        with torch.serialization.safe_globals(CHECKPOINT_SAFE_TYPES):
            checkpoint = torch.load(info.checkpoint, map_location=DEVICE, weights_only=True)
        self.model = BUILDERS[info.key]().to(DEVICE)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()
        self._warmed_up = False

    @torch.inference_mode()
    def detect(self, photo: Image.Image) -> DetectionRun:
        """Detects components in a photo. The timer covers the forward pass and post-processing, including NMS."""
        pixels, scale, pad = letterbox(photo)
        image = torch.from_numpy(pixels).permute(2, 0, 1).float().div(255).unsqueeze(0).to(DEVICE)

        # The first passes set up the GPU and are slow, so they are run untimed, as in the report.
        if not self._warmed_up:
            for _ in range(WARMUP_PASSES):
                self.model(image)
            self._warmed_up = True

        wait_for_gpu()
        start = time.perf_counter()
        output = self.model(image)[0]
        wait_for_gpu()
        inference_ms = 1000 * (time.perf_counter() - start)

        boxes = to_photo_coordinates(output["boxes"].cpu(), scale, pad, photo.size)
        detections = [
            Detection(CLASS_NAMES[label - 1], score, tuple(box))
            for label, score, box in zip(output["labels"].tolist(), output["scores"].tolist(), boxes.tolist())
        ]
        detections.sort(key=lambda detection: detection.score, reverse=True)
        return DetectionRun(tuple(detections), inference_ms, DEVICE_NAME)


def to_photo_coordinates(boxes: torch.Tensor, scale: float, pad: tuple[int, int], photo_size: tuple[int, int]) -> torch.Tensor:
    """Reverses the letterbox: maps boxes from the 640 x 640 input back to the original photo."""
    offset = torch.tensor([*pad, *pad], dtype=boxes.dtype)
    limits = torch.tensor([*photo_size, *photo_size], dtype=boxes.dtype)
    return ((boxes - offset) / scale).clamp(min=torch.zeros(4, dtype=boxes.dtype), max=limits)
