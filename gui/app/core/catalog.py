"""The two detectors compared in the report, and the facts the report and notebooks give about them."""

from dataclasses import dataclass
from pathlib import Path

CHECKPOINT_DIR = Path(__file__).resolve().parents[2] / "checkpoints"

# Labels 1, 2, 3 of both models, in this order.
CLASS_NAMES = ("LED", "Resistor", "Capacitor")

# Circuit reference designators, as printed on a PCB's silkscreen (an LED is a diode).
DESIGNATORS = {"LED": "D", "Resistor": "R", "Capacitor": "C"}

# The example lab component list from YOLO_Project.ipynb, standing in for a real lab sheet.
EXAMPLE_LAB_LIST = {"LED": 2, "Resistor": 4, "Capacitor": 1}

# The range of the report's threshold search.
MIN_CONFIDENCE = 0.05
MAX_CONFIDENCE = 0.95


@dataclass(frozen=True)
class ModelInfo:
    key: str
    name: str
    architecture: str
    checkpoint: Path
    thresholds: dict[str, float]  # Validation-selected thresholds from the report. The first is the default.
    report: dict[str, str]  # Results on the 50 original test images.


MODELS = {
    "yolo": ModelInfo(
        key="yolo",
        name="YOLO",
        architecture="YOLOv8-style, ResNet-50, one-stage",
        checkpoint=CHECKPOINT_DIR / "yolo_best.pt",
        thresholds={"Detection": 0.55, "Counting": 0.42},
        report={
            "mAP@0.5": "0.9957",
            "mAP@0.5:0.95": "0.5876",
            "Precision": "0.9918",
            "Recall": "0.9529",
            "F1": "0.9720",
            "Latency (T4)": "44.10 ms",
            "FPS (T4)": "22.68",
            "Parameters": "30.89 M",
        },
    ),
    "frcnn": ModelInfo(
        key="frcnn",
        name="Faster R-CNN",
        architecture="ResNet-50 FPN, two-stage",
        checkpoint=CHECKPOINT_DIR / "faster_rcnn_best.pt",
        thresholds={"Detection": 0.84},
        report={
            "mAP@0.5": "0.9894",
            "mAP@0.5:0.95": "0.6375",
            "Precision": "0.9759",
            "Recall": "0.9529",
            "F1": "0.9643",
            "Latency (T4)": "70.08 ms",
            "FPS (T4)": "14.27",
            "Parameters": "41.31 M",
        },
    ),
}
