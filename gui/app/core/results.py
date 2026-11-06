"""What a detection run produces, and the report's counting and inventory check on top of it."""

from collections import Counter
from dataclasses import dataclass

from app.core.catalog import CLASS_NAMES, DESIGNATORS


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]  # (x1, y1, x2, y2) in original photo pixels


@dataclass(frozen=True)
class DetectionRun:
    detections: tuple[Detection, ...]  # Highest score first
    inference_ms: float
    device: str


def count_components(detections: list[Detection]) -> dict[str, int]:
    """Counts the detections of each class."""
    counts = Counter(detection.label for detection in detections)
    return {name: counts[name] for name in CLASS_NAMES}


def inventory_status(found: int, required: int) -> str:
    """Compares a predicted count with the lab list's required quantity."""
    difference = found - required
    if difference < 0:
        return f"{-difference} missing"
    if difference > 0:
        return f"{difference} excess"
    return "OK"


def designators(detections: list[Detection]) -> list[str]:
    """Names each detection like a circuit part: D1, R1, R2, C1, numbered within its class."""
    seen = Counter()
    names = []
    for detection in detections:
        seen[detection.label] += 1
        names.append(f"{DESIGNATORS[detection.label]}{seen[detection.label]}")
    return names
