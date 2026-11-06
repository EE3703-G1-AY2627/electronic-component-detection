"""Image preparation, matching ComponentDataset and check_photo in YOLO_Project.ipynb."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE = 640
PAD_VALUE = 114


def load_photo(path: str | Path) -> Image.Image:
    """Loads a photo as upright RGB, applying its EXIF rotation."""
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def letterbox(image: Image.Image, size: int = IMAGE_SIZE) -> tuple[np.ndarray, float, tuple[int, int]]:
    """
    Resizes an image so its longer side is `size`, keeping its aspect ratio, then centres it on a grey square.

    Returns the pixels (size, size, 3), the resize factor, and the (left, top) padding in pixels.
    """
    width, height = image.size
    scale = size / max(width, height)
    new_width, new_height = round(width * scale), round(height * scale)
    resized = image.resize((new_width, new_height), Image.Resampling.BILINEAR)

    pad_left, pad_top = (size - new_width) // 2, (size - new_height) // 2
    canvas = Image.new("RGB", (size, size), (PAD_VALUE, PAD_VALUE, PAD_VALUE))
    canvas.paste(resized, (pad_left, pad_top))
    return np.array(canvas), scale, (pad_left, pad_top)
