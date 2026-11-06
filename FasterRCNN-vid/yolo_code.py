"""
Model and data code for YOLO_Vid.ipynb.

Everything below the settings is copied unchanged from the code cells of YOLO_Project.ipynb, so this is exactly
the model that was trained. Only these settings differ, because the notebook's folder locations are for the SoC cluster.
"""
import os
import random
import tempfile
import time

import numpy as np
import torch

SEED = 42
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__)) # This folder, which holds dataset.zip
LOCAL_DATA_DIR = os.path.join(tempfile.gettempdir(), "yolo_vid_data") # The unzipped dataset, on the local disk
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------- YOLO_Project.ipynb, cell 5 --------------------
import zipfile # Used to extract the dataset archive

# --- Dataset Settings ---
DATASET_ZIP = os.path.join(PROJECT_DIR, "dataset.zip") # The zipped dataset in the project folder
# An empty file created after extraction, so the zip is only extracted once per compute node.
EXTRACTED_MARKER = os.path.join(LOCAL_DATA_DIR, ".extracted")
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
LABEL_EXTENSIONS = (".txt",) # One YOLO-format label file per image


def split_dirs(split: str) -> tuple[str, str]:
    """
    Returns the image folder and label folder of one dataset split.

    Inputs:
        - split (str): "train", "val" or "test".
    Outputs:
        - image_dir (str): Path to the split's images folder.
        - label_dir (str): Path to the split's labels folder.
    """
    return os.path.join(LOCAL_DATA_DIR, split, "images"), os.path.join(LOCAL_DATA_DIR, split, "labels")


def extract_dataset() -> None:
    """
    Extracts dataset.zip from the project folder to the local disk. Skipped if it was already extracted.

    Inputs: None
    Outputs: None
    """
    # The marker file exists, so the dataset was already extracted on this node.
    if os.path.isfile(EXTRACTED_MARKER):
        return
    if not os.path.isfile(DATASET_ZIP):
        raise FileNotFoundError(f"dataset.zip not found. Upload it to {PROJECT_DIR} first.")

    with zipfile.ZipFile(DATASET_ZIP) as archive:
        archive.extractall(LOCAL_DATA_DIR)
    # Create the (empty) marker file to record that extraction is done.
    open(EXTRACTED_MARKER, "w").close()


def check_layout() -> None:
    """
    Checks that every split has an images folder and a labels folder.
    A common mistake is zipping the dataset folder itself, which adds an extra folder level.

    Inputs: None
    Outputs: None (raises FileNotFoundError if a folder is missing)
    """
    for split in SPLITS:
        for directory in split_dirs(split):
            if not os.path.isdir(directory):
                raise FileNotFoundError(
                    f"Missing {directory}. Found at the top of the zip: {sorted(os.listdir(LOCAL_DATA_DIR))}. "
                    "Zip the contents of the dataset folder, not the folder itself."
                )


def check_split(split: str) -> dict[str, int]:
    """
    Checks that every image in a split has a label file, and counts the images and labels.

    Inputs:
        - split (str): "train", "val" or "test".
    Outputs:
        - summary (dict): Number of images, label files, negative images (empty label file,
                          i.e. no components) and label files that have no matching image.
    """
    def file_stems(directory: str, extensions: tuple[str, ...]) -> set[str]:
        # File names without their extension, e.g. "img_001.jpg" -> "img_001".
        # Images and labels are matched by this name.
        return {os.path.splitext(name)[0] for name in os.listdir(directory) if name.lower().endswith(extensions)}

    def is_negative(stem: str) -> bool:
        # A negative image has an empty label file: it contains no components.
        with open(os.path.join(label_dir, f"{stem}.txt")) as file:
            return not file.read().strip()

    image_dir, label_dir = split_dirs(split)
    image_stems = file_stems(image_dir, IMAGE_EXTENSIONS)
    label_stems = file_stems(label_dir, LABEL_EXTENSIONS)

    # Every image must have a label file (even if it is empty).
    missing_labels = image_stems - label_stems
    if missing_labels:
        raise FileNotFoundError(
            f"{split}: {len(missing_labels)} images have no label file, e.g. {sorted(missing_labels)[:5]}"
        )

    return {
        "images": len(image_stems),
        "labels": len(label_stems),
        "negatives": sum(is_negative(stem) for stem in image_stems),
        "orphan_labels": len(label_stems - image_stems), # Label files without a matching image
    }


def print_split_summary(split: str, summary: dict[str, int]) -> None:
    """
    Prints the counts returned by check_split on one line.

    Inputs:
        - split (str): Name of the split.
        - summary (dict): Output of check_split.
    Outputs: None
    """
    print(
        f"{split:>5}: {summary['images']} images | {summary['labels']} labels | "
        f"{summary['negatives']} negatives | {summary['orphan_labels']} labels without an image"
    )

# -------------------- YOLO_Project.ipynb, cell 8 --------------------
import matplotlib.pyplot as plt # Used for plotting and visualisation
from matplotlib.patches import Rectangle # Used to draw bounding boxes on plots
from PIL import Image, ImageOps # Used for loading images and fixing their rotation

# Class names in YOLO class_id order (0 = LED, 1 = Resistor, 2 = Capacitor), with one plot colour per class.
CLASS_NAMES = ("LED", "Resistor", "Capacitor")
CLASS_COLOURS = ("tab:red", "tab:blue", "tab:green")
SAMPLES_PER_SPLIT = 3 # Number of images to draw from each split


def list_images(split: str) -> list[str]:
    """
    Lists the image file names of one split, in sorted order.

    Inputs:
        - split (str): "train", "val" or "test".
    Outputs:
        - image_names (list of str): Sorted image file names, e.g. ["img_001.jpg", ...].
    """
    image_dir, _ = split_dirs(split)
    return sorted(name for name in os.listdir(image_dir) if name.lower().endswith(IMAGE_EXTENSIONS))


def image_path_for(split: str, image_name: str) -> str:
    """
    Returns the full path of an image file.
    Inputs: split (str), image_name (str). Output: path (str).
    """
    return os.path.join(split_dirs(split)[0], image_name)


def label_path_for(split: str, image_name: str) -> str:
    """
    Returns the full path of an image's label file (same name, .txt extension).
    Inputs: split (str), image_name (str). Output: path (str).
    """
    return os.path.join(split_dirs(split)[1], f"{os.path.splitext(image_name)[0]}.txt")


def load_image(image_path: str) -> Image.Image:
    """
    Loads an image as RGB.
    Phone photos store their rotation in EXIF metadata. `exif_transpose` applies that rotation,
    so the image is upright and matches the labels.

    Inputs:
        - image_path (str): Path to the image file.
    Outputs:
        - image (PIL.Image): The upright RGB image.
    """
    return ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")


def read_yolo_labels(label_path: str) -> list[tuple[int, float, float, float, float]]:
    """
    Reads a YOLO label file and checks that every line is valid.

    Inputs:
        - label_path (str): Path to the .txt label file.
    Outputs:
        - labels (list of tuples): One (class_id, x_center, y_center, width, height) per object,
                                   with coordinates as fractions [0, 1] of the image size.
                                   An empty list for a negative image.
    """
    def parse(line: str, line_number: int) -> tuple[int, float, float, float, float]:
        # The same error is raised for every kind of invalid line, showing the file and line number.
        error = ValueError(f"{label_path}, line {line_number}: invalid label '{line.strip()}'")
        # A valid line has exactly 5 values: class_id x_center y_center width height
        values = line.split()
        if len(values) != 5:
            raise error
        try:
            class_id, coordinates = int(values[0]), tuple(map(float, values[1:]))
        except ValueError:
            raise error from None
        # The class must be one of our 3 classes, and every coordinate must be inside [0, 1].
        if not 0 <= class_id < len(CLASS_NAMES) or not all(0 <= c <= 1 for c in coordinates):
            raise error
        return class_id, *coordinates

    # Parse every non-empty line (line numbers start at 1 for the error message).
    with open(label_path) as file:
        return [parse(line, line_number) for line_number, line in enumerate(file, start=1) if line.strip()]


def show_label_samples(samples_per_split: int = SAMPLES_PER_SPLIT, seed: int = SEED) -> None:
    """
    Draws a few random images from each split with their ground-truth boxes.
    One row per split (train, val, test).

    Inputs:
        - samples_per_split (int): Number of images to draw per split.
        - seed (int): Random seed, so the same images are picked every run.
    Outputs: None (shows a figure)
    """
    def draw_yolo_labels(ax, split: str, image_name: str) -> None:
        image = load_image(image_path_for(split, image_name))
        width, height = image.size
        labels = read_yolo_labels(label_path_for(split, image_name))

        ax.imshow(image)
        for class_id, x_center, y_center, box_width, box_height in labels:
            # Convert the YOLO centre format (fractions) to the top-left corner in pixels.
            x1, y1 = (x_center - box_width / 2) * width, (y_center - box_height / 2) * height
            colour = CLASS_COLOURS[class_id]
            # Draw the box outline, then the class name in a coloured tag at its top-left corner.
            ax.add_patch(Rectangle((x1, y1), box_width * width, box_height * height, fill=False, edgecolor=colour, linewidth=2))
            ax.text(x1, y1, CLASS_NAMES[class_id], color="white", fontsize=8, va="bottom",
                    bbox=dict(facecolor=colour, edgecolor="none", pad=1))
        ax.set_title(f"{split} | {image_name} | {len(labels)} objects | {width}×{height}", fontsize=9)

    # A separate random generator, so this plot does not change the global random state.
    rng = random.Random(seed)
    _, axes = plt.subplots(len(SPLITS), samples_per_split, figsize=(4 * samples_per_split, 4 * len(SPLITS)), squeeze=False)

    for row, split in enumerate(SPLITS):
        image_names = list_images(split)
        # Pick random images from this split (fewer if the split is very small).
        for ax, image_name in zip(axes[row], rng.sample(image_names, min(samples_per_split, len(image_names)))):
            draw_yolo_labels(ax, split, image_name)
        for ax in axes[row]:
            ax.axis("off")

    plt.tight_layout()
    plt.show()

# -------------------- YOLO_Project.ipynb, cell 11 --------------------
from collections import Counter # Used for counting boxes per class

from torch.utils.data import DataLoader, Dataset

IMAGE_SIZE = 640 # Every image is letterboxed to 640 x 640
PAD_VALUE = 114 # Grey colour (114, 114, 114) used for the padding


# --- Letterboxing ---
def letterbox(
    image: Image.Image,
    size: int = IMAGE_SIZE
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """
    Resizes an image so its longer side is `size`, keeping its aspect ratio,
    then centres it on a grey size x size canvas.

    Inputs:
        - image (PIL.Image): The original RGB image of width W and height H.
        - size (int): Side length of the square output (640).
    Outputs:
        - pixels (np.ndarray): The letterboxed image, shape (size, size, 3), dtype uint8.
        - scale (float): The resize factor s = size / max(W, H).
        - pad (tuple of int): (pad_left, pad_top), the padding added on the left and top in pixels.
    """
    # 1. Resize so that the longer side becomes `size`
    width, height = image.size
    scale = size / max(width, height)
    new_width, new_height = round(width * scale), round(height * scale)
    resized = image.resize((new_width, new_height), Image.Resampling.BILINEAR)

    # 2. Paste the resized image in the centre of a grey square canvas
    pad_left, pad_top = (size - new_width) // 2, (size - new_height) // 2
    canvas = Image.new("RGB", (size, size), (PAD_VALUE, PAD_VALUE, PAD_VALUE))
    canvas.paste(resized, (pad_left, pad_top))
    return np.array(canvas), scale, (pad_left, pad_top)


def yolo_to_letterboxed_xyxy(
    labels: list[tuple[int, float, float, float, float]],
    width: int,
    height: int,
    scale: float,
    pad: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Converts YOLO labels into boxes (x1, y1, x2, y2) in pixels of the letterboxed image.
    This follows steps 1 to 4 in the markdown above.

    Inputs:
        - labels (list of tuples): (class_id, x_center, y_center, width, height) from read_yolo_labels.
        - width, height (int): Size of the original image in pixels (W, H).
        - scale (float): The letterbox resize factor s.
        - pad (tuple of int): The letterbox padding (p_x, p_y).
    Outputs:
        - boxes (np.ndarray): Shape (N, 4) as (x1, y1, x2, y2) in letterboxed pixels.
        - labels (np.ndarray): Shape (N,), class labels 1 = LED, 2 = Resistor, 3 = Capacitor.
    """
    # Negative image: return empty arrays with the correct shapes.
    if not labels:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    # Transpose so that each variable holds one column, e.g. x_center has shape (N,).
    class_ids, x_center, y_center, box_width, box_height = np.asarray(labels, dtype=np.float32).T
    # Steps 1 and 2: centre format (fractions) -> corner format in original-image pixels.
    boxes = np.stack(
        (
            (x_center - box_width / 2) * width, # x1 (left)
            (y_center - box_height / 2) * height, # y1 (top)
            (x_center + box_width / 2) * width, # x2 (right)
            (y_center + box_height / 2) * height, # y2 (bottom)
        ),
        axis=1,
    )
    # Steps 3 and 4: apply the resize, then shift by the padding.
    boxes = boxes * scale + np.array([pad[0], pad[1], pad[0], pad[1]], dtype=np.float32)
    # Add 1 to every class_id, since label 0 is kept for the background.
    return boxes.astype(np.float32), class_ids.astype(np.int64) + 1


# --- Custom Dataset Class ---
class ComponentDataset(Dataset):
    """
    Custom Dataset for our electronic component images.
    Inherits from torch.utils.data.Dataset, which is required to work with PyTorch's DataLoader.
    Every image is loaded and letterboxed once, when the dataset is created, and kept in memory.
    """
    def __init__(self, split: str, transform=None):
        """
        Loads every image and label of one split into memory.

        Inputs:
            - split (str): "train", "val" or "test".
            - transform (callable or None): Augmentation applied in __getitem__ (training only).
        Outputs: None
        """
        self.split = split
        self.transform = transform
        image_dir = os.path.join(LOCAL_DATA_DIR, split, "images")
        # Sort the names so the order (and so each index) is the same every run.
        self.image_names = sorted(name for name in os.listdir(image_dir) if name.lower().endswith(IMAGE_EXTENSIONS))
        # Cache of (pixels, boxes, labels, meta) for every image.
        self.samples = [self._load(os.path.join(image_dir, name), name) for name in self.image_names]

    def _load(self, image_path: str, image_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """
        Loads one image, letterboxes it, and converts its labels to letterboxed boxes.

        Inputs:
            - image_path (str): Path to the image file.
            - image_name (str): The image file name (used to find its label file).
        Outputs:
            - pixels (np.ndarray): Letterboxed image, shape (640, 640, 3).
            - boxes (np.ndarray): Shape (N, 4) as (x1, y1, x2, y2).
            - labels (np.ndarray): Shape (N,), values 1 to 3.
            - meta (dict): Image name, original size, scale and padding, used later to map
                           predictions back to the original photo.
        """
        # Apply the EXIF rotation, so the image is upright and matches the labels.
        image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        width, height = image.size
        pixels, scale, pad = letterbox(image)
        boxes, labels = yolo_to_letterboxed_xyxy(
            read_yolo_labels(label_path_for(self.split, image_name)), width, height, scale, pad
        )
        meta = {"image_name": image_name, "original_size": (width, height), "scale": scale, "pad": pad}
        return pixels, boxes, labels, meta

    def __len__(self) -> int:
        """
        Returns the number of images in the split. Required by torch.utils.data.Dataset.
        """
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict]:
        """
        Returns one image and its targets. Required by torch.utils.data.Dataset and called by DataLoader.

        Inputs:
            - index (int): Index of the image to fetch.
        Outputs:
            - image (Tensor): Shape (3, 640, 640), float32 with values in [0, 1].
            - target (dict): 'boxes' (Tensor, shape (N, 4)), 'labels' (Tensor, shape (N,)) and the meta fields.
        """
        pixels, boxes, labels, meta = self.samples[index]
        # Augment copies, so the cached original sample is never changed.
        if self.transform is not None:
            pixels, boxes, labels = self.transform(pixels.copy(), boxes.copy(), labels.copy())

        # Convert (H, W, C) uint8 values 0-255 to a (C, H, W) float tensor with values 0-1.
        image = torch.from_numpy(np.ascontiguousarray(pixels)).permute(2, 0, 1).float() / 255
        target = {"boxes": torch.from_numpy(boxes).float(), "labels": torch.from_numpy(labels).long(), **meta}
        return image, target


# --- Custom Collate Function ---
def collate(batch: list[tuple[torch.Tensor, dict]]) -> tuple[torch.Tensor, list[dict]]:
    """
    Custom collate function for PyTorch's DataLoader.
    The default collate function tries to stack everything into one tensor, which fails here
    because each image has a different number of boxes. So the images are stacked into one tensor,
    while the targets are kept as a Python list of dicts.

    Inputs:
        - batch (list of tuples): (image, target) pairs returned by __getitem__.
    Outputs:
        - images (Tensor): Shape (B, 3, 640, 640).
        - targets (list of dict): One target dict per image.
    """
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)

# -------------------- YOLO_Project.ipynb, cell 27 --------------------
from torch import nn


# --- Conv Block ---
class Conv(nn.Module):
    """
    The basic YOLOv8 block: Conv2d -> BatchNorm2d -> SiLU.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 1, stride: int = 1):
        """
        Inputs:
            - in_channels (int): Number of input channels.
            - out_channels (int): Number of output channels (number of filters).
            - kernel_size (int): Size of the square filter (1 or 3).
            - stride (int): 1 keeps H and W the same; 2 halves them.
        Outputs: None
        """
        super().__init__()

        # padding = kernel_size // 2 keeps H and W unchanged when stride = 1.
        # bias=False because the BatchNorm that follows has its own shift (beta), so a bias would be redundant.
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Inputs:
            - x (Tensor): Shape (B, in_channels, H, W).
        Outputs:
            - (Tensor): Shape (B, out_channels, H / stride, W / stride).
        """
        return self.act(self.bn(self.conv(x)))


# --- Bottleneck Block ---
class Bottleneck(nn.Module):
    """
    Two 3x3 Conv blocks, with an optional shortcut that adds the input back to the output.
    """
    def __init__(self, channels: int, shortcut: bool = True):
        """
        Inputs:
            - channels (int): Number of input and output channels (unchanged by this block).
            - shortcut (bool): If True, the output is x + conv2(conv1(x)).
        Outputs: None
        """
        super().__init__()
        self.conv1 = Conv(channels, channels, kernel_size=3, stride=1)
        self.conv2 = Conv(channels, channels, kernel_size=3, stride=1)
        self.shortcut = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Inputs:
            - x (Tensor): Shape (B, channels, H, W).
        Outputs:
            - (Tensor): Same shape as x.
        """
        out = self.conv2(self.conv1(x))
        return x + out if self.shortcut else out


# --- C2f Block ---
class C2f(nn.Module):
    """
    C2f block: a 1x1 Conv whose output is split into two halves. The second half goes through a chain
    of Bottlenecks, and every intermediate output is kept. All outputs are then concatenated
    and mixed by a final 1x1 Conv.
    """
    def __init__(self, in_channels: int, out_channels: int, num_bottlenecks: int = 1, shortcut: bool = False):
        """
        Inputs:
            - in_channels (int): Number of input channels.
            - out_channels (int): Number of output channels.
            - num_bottlenecks (int): Number of Bottleneck blocks in the chain (n).
            - shortcut (bool): Whether the Bottlenecks use shortcuts (False in the neck, as in YOLOv8).
        Outputs: None
        """
        super().__init__()

        # Each of the two halves has h = out_channels / 2 channels.
        self.hidden_channels = out_channels // 2

        # 1x1 Conv that produces 2h channels, which are split into the two halves in forward().
        self.conv_in = Conv(
            in_channels=in_channels,
            out_channels=2 * self.hidden_channels,
            kernel_size=1
        )

        self.bottlenecks = nn.ModuleList(
            Bottleneck(
                channels=self.hidden_channels,
                shortcut=shortcut
            ) for _ in range(num_bottlenecks)
        )

        # Final 1x1 Conv: takes the 2 halves plus the n Bottleneck outputs, so (2 + n) * h channels.
        self.conv_out = Conv(
            in_channels=(2 + num_bottlenecks) * self.hidden_channels,
            out_channels=out_channels,
            kernel_size=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Inputs:
            - x (Tensor): Shape (B, in_channels, H, W).
        Outputs:
            - (Tensor): Shape (B, out_channels, H, W).
        """
        # Split the 2h channels into two halves, y0 and y1, each with h channels.
        outputs = list(self.conv_in(x).chunk(2, dim=1))

        # Each Bottleneck takes the most recent output, and its result is added to the list.
        for bottleneck in self.bottlenecks:
            outputs.append(bottleneck(outputs[-1]))

        # Concatenate y0, y1, ..., y(n+1) along the channel dimension, then mix them with a 1x1 Conv.
        return self.conv_out(torch.cat(outputs, dim=1))

# -------------------- YOLO_Project.ipynb, cell 29 --------------------
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.ops import FrozenBatchNorm2d # BatchNorm with fixed (non-trainable) statistics and parameters


class ResNet50Backbone(nn.Module):
    """
    Pretrained ResNet-50 that returns the outputs of its 4 residual stages (C2, C3, C4, C5).
    Shared unchanged with our Faster R-CNN.
    """
    # Number of channels of C2, C3, C4 and C5.
    out_channels = (256, 512, 1024, 2048)

    def __init__(self, pretrained: bool = True, freeze_early_layers: bool = True):
        """
        Inputs:
            - pretrained (bool): If True, load the ImageNet weights.
            - freeze_early_layers (bool): If True, the stem and layer1 are not trained.
        Outputs: None
        """
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None

        # Replace every BatchNorm with FrozenBatchNorm2d, which keeps ImageNet's statistics fixed.
        resnet = resnet50(
            weights=weights,
            norm_layer=FrozenBatchNorm2d
        )

        # Keep only the convolutional stages. ResNet's final pooling and classification layers are not needed.
        # Stem: 7x7 conv (stride 2) + max pool (stride 2), so the image is 4x smaller after the stem.
        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool
        )
        self.layer1 = resnet.layer1 # Outputs C2, stride 4
        self.layer2 = resnet.layer2 # Outputs C3, stride 8
        self.layer3 = resnet.layer3 # Outputs C4, stride 16
        self.layer4 = resnet.layer4 # Outputs C5, stride 32

        # Freeze the stem and layer1: their weights do not receive gradients and are not updated.
        if freeze_early_layers:
            for module in (self.stem, self.layer1):
                for param in module.parameters():
                    param.requires_grad_(False)

        # ImageNet mean and standard deviation, shaped (1, 3, 1, 1) so they apply to every pixel of each channel.
        # Stored as buffers so they move to the GPU with the model; persistent=False keeps them out of checkpoints.
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Inputs:
            - x (Tensor): Images, shape (B, 3, 640, 640), values in [0, 1].
        Outputs:
            - c2 (Tensor): Shape (B, 256, 160, 160).
            - c3 (Tensor): Shape (B, 512, 80, 80).
            - c4 (Tensor): Shape (B, 1024, 40, 40).
            - c5 (Tensor): Shape (B, 2048, 20, 20).
        """
        # ImageNet normalisation, done here so the dataset only has to supply values in [0, 1].
        x = (x - self.mean) / self.std
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2, c3, c4, c5

# -------------------- YOLO_Project.ipynb, cell 31 --------------------
class PANFPN(nn.Module):
    """
    PAN-FPN neck: fuses the backbone outputs C3, C4, C5 into P3, P4, P5.
    1. 1x1 Convs reduce the channels: C3, C4, C5 -> R3, R4, R5.
    2. Top-down path (FPN): deep information flows from R5 down to the finer maps.
    3. Bottom-up path (PAN): detailed information flows from P3 back up to the coarser maps.
    """
    def __init__(
        self,
        in_channels: tuple[int, int, int] = (512, 1024, 2048),
        channels: tuple[int, int, int] = (128, 256, 512),
        num_bottlenecks: int = 1
    ):
        """
        Inputs:
            - in_channels (tuple of int): Channels of C3, C4, C5 from the backbone.
            - channels (tuple of int): Channels of P3, P4, P5 (YOLOv8s's values).
            - num_bottlenecks (int): Number of Bottlenecks in each C2f block.
        Outputs: None
        """
        super().__init__()
        c3, c4, c5 = channels

        # 1x1 Convs that reduce the channels of C3, C4, C5 (H and W unchanged).
        self.reduce_c3 = Conv(in_channels[0], c3, kernel_size=1)
        self.reduce_c4 = Conv(in_channels[1], c4, kernel_size=1)
        self.reduce_c5 = Conv(in_channels[2], c5, kernel_size=1)

        # Doubles H and W by repeating values (no learned weights).
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        # Top-down path: the input channels are the sum of the two concatenated maps.
        self.top_down_p4 = C2f(c5 + c4, c4, num_bottlenecks)
        self.top_down_p3 = C2f(c4 + c3, c3, num_bottlenecks)

        # Bottom-up path: a 3x3, stride-2 Conv halves H and W before each concatenation.
        self.downsample_p3 = Conv(c3, c3, kernel_size=3, stride=2)
        self.bottom_up_p4 = C2f(c3 + c4, c4, num_bottlenecks)

        self.downsample_p4 = Conv(c4, c4, kernel_size=3, stride=2)
        self.bottom_up_p5 = C2f(c4 + c5, c5, num_bottlenecks)

    def forward(
        self,
        c3: torch.Tensor,
        c4: torch.Tensor,
        c5: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Inputs:
            - c3, c4, c5 (Tensor): Backbone outputs, shapes (B, 512, 80, 80), (B, 1024, 40, 40), (B, 2048, 20, 20).
        Outputs:
            - out_p3, out_p4, out_p5 (Tensor): Shapes (B, 128, 80, 80), (B, 256, 40, 40), (B, 512, 20, 20).
        """
        # 1. Channel reduction: R3, R4, R5 (variables named p3, p4, p5 here)
        p3 = self.reduce_c3(c3)
        p4 = self.reduce_c4(c4)
        p5 = self.reduce_c5(c5)

        # 2. Top-down path: T4 = C2f([up(R5), R4]), P3 = C2f([up(T4), R3])
        top_down_p4 = self.top_down_p4(torch.cat([self.upsample(p5), p4], dim=1))
        out_p3 = self.top_down_p3(torch.cat([self.upsample(top_down_p4), p3], dim=1))

        # 3. Bottom-up path: P4 = C2f([down(P3), T4]), P5 = C2f([down(P4), R5])
        out_p4 = self.bottom_up_p4(torch.cat([self.downsample_p3(out_p3), top_down_p4], dim=1))
        out_p5 = self.bottom_up_p5(torch.cat([self.downsample_p4(out_p4), p5], dim=1))

        return out_p3, out_p4, out_p5

# -------------------- YOLO_Project.ipynb, cell 36 --------------------
import math


# --- Decoupled Head ---
class DecoupledHead(nn.Module):
    """
    Detection head with two separate branches at each of the 3 levels (P3, P4, P5):
    a box branch (DFL distribution logits) and a class branch (class logits).
    """
    def __init__(
        self,
        in_channels: tuple[int, int, int] = (128, 256, 512),
        num_classes: int = 3,
        reg_max: int = 16,
        strides: tuple[int, int, int] = (8, 16, 32),
        image_size: int = 640
    ):
        """
        Inputs:
            - in_channels (tuple of int): Channels of P3, P4, P5 from the neck.
            - num_classes (int): Number of object classes (3, no background class).
            - reg_max (int): Number of DFL bins per box edge (16, for distances 0 to 15).
            - strides (tuple of int): Downsampling factor of each level.
            - image_size (int): Input image size, used for the class bias initialisation.
        Outputs: None
        """
        super().__init__()

        self.num_classes = num_classes
        self.reg_max = reg_max

        # Hidden widths of the two branches, using YOLOv8's formulas: box = 64, class = 128.
        box_channels = max(16, in_channels[0] // 4, 4 * reg_max)
        cls_channels = max(in_channels[0], min(num_classes, 100))

        # Box branch for each level: Conv 3x3 -> Conv 3x3 -> plain 1x1 Conv2d.
        # Output: 4 edges x 16 bins = 64 distribution logits per anchor point.
        self.box_branches = nn.ModuleList(
            nn.Sequential(
                Conv(channels, box_channels, kernel_size=3),
                Conv(box_channels, box_channels, kernel_size=3),
                nn.Conv2d(box_channels, 4 * reg_max, kernel_size=1)
            )
            for channels in in_channels
        )

        # Class branch for each level: same structure, outputs one logit per class.
        self.cls_branches = nn.ModuleList(
            nn.Sequential(
                Conv(channels, cls_channels, kernel_size=3),
                Conv(cls_channels, cls_channels, kernel_size=3),
                nn.Conv2d(cls_channels, num_classes, kernel_size=1)
            )
            for channels in in_channels
        )

        self._init_biases(strides, image_size)

    def _init_biases(self, strides: tuple[int, int, int], image_size: int) -> None:
        """
        Sets the starting biases of the final layers (see "Bias initialisation" above).
        Inputs: strides (tuple of int), image_size (int). Outputs: None
        """
        for box_branch, cls_branch, stride in zip(self.box_branches, self.cls_branches, strides):
            # Box: every bin gets the same bias, so the starting distribution is roughly uniform.
            nn.init.constant_(box_branch[-1].bias, 1.0)
            # Class: b = log(5 / (n_c * (640 / s)^2)), so every class score starts close to 0.
            nn.init.constant_(cls_branch[-1].bias, math.log(5 / self.num_classes / (image_size / stride) ** 2))

    def forward(self, features: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Inputs:
            - features (tuple of Tensor): (P3, P4, P5) from the neck.
        Outputs:
            - box_distributions (Tensor): Shape (B, 8400, 64), DFL logits for the 4 edges of each anchor point.
            - cls_logits (Tensor): Shape (B, 8400, 3), raw class scores (before sigmoid).
        """
        box_outputs = []
        cls_outputs = []
        for feature, box_branch, cls_branch in zip(features, self.box_branches, self.cls_branches):
            # flatten(2) joins the H and W dimensions: (B, C, H, W) -> (B, C, H*W).
            box_outputs.append(box_branch(feature).flatten(2))
            cls_outputs.append(cls_branch(feature).flatten(2))

        # Join the 3 levels (80*80 + 40*40 + 20*20 = 8400 anchor points),
        # then move the channels last: (B, C, 8400) -> (B, 8400, C).
        box_distributions = torch.cat(box_outputs, dim=2).permute(0, 2, 1)
        cls_logits = torch.cat(cls_outputs, dim=2).permute(0, 2, 1)
        return box_distributions, cls_logits


# --- Anchor Points ---
def make_anchor_points(
    features: tuple[torch.Tensor, ...],
    strides: tuple[int, ...] = (8, 16, 32),
    offset: float = 0.5
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Creates the anchor point (centre of each grid cell) for every location on the 3 feature maps.

    Inputs:
        - features (tuple of Tensor): (P3, P4, P5), only their shapes are used.
        - strides (tuple of int): Downsampling factor of each level.
        - offset (float): 0.5 puts the point in the centre of the cell.
    Outputs:
        - anchor_points (Tensor): Shape (8400, 2) as (x, y) in grid units of each level.
        - stride_tensor (Tensor): Shape (8400, 1), the stride of each anchor point.
                                  Multiplying by it converts grid units to pixels.
    """
    anchor_points = []
    stride_tensor = []

    for feature, stride in zip(features, strides):
        _, _, height, width = feature.shape
        dtype, device = feature.dtype, feature.device

        # Cell centres along each axis: 0.5, 1.5, 2.5, ...
        xs = torch.arange(width, dtype=dtype, device=device) + offset
        ys = torch.arange(height, dtype=dtype, device=device) + offset
        # Every (row, column) combination; "ij" indexing means rows (y) first, then columns (x).
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

        # Stack into (x, y) pairs and flatten to (H*W, 2), in the same row-by-row order as the head's flatten(2).
        anchor_points.append(torch.stack((grid_x, grid_y), dim=-1).view(-1, 2))
        stride_tensor.append(torch.full((height * width, 1), stride, dtype=dtype, device=device))

    return torch.cat(anchor_points), torch.cat(stride_tensor)


# --- DFL Decoding ---
def decode_distribution(box_distributions: torch.Tensor, reg_max: int = 16) -> torch.Tensor:
    """
    Converts the DFL logits into the 4 edge distances (l, t, r, b), using the expected value
    d = sum over k of k * softmax(z)_k.

    Inputs:
        - box_distributions (Tensor): Shape (..., 4 * reg_max), e.g. (B, 8400, 64).
        - reg_max (int): Number of bins per edge (16).
    Outputs:
        - distances (Tensor): Shape (..., 4), each value in [0, 15] grid units.
    """
    # Split the 64 logits into 4 edges x 16 bins, then softmax over the bins of each edge.
    probabilities = box_distributions.unflatten(-1, (4, reg_max)).softmax(dim=-1)
    # Bin values 0, 1, ..., 15.
    bins = torch.arange(reg_max, dtype=probabilities.dtype, device=probabilities.device)
    # Matrix multiplication gives sum(k * p_k) for each edge.
    return probabilities @ bins


def distances_to_boxes(distances: torch.Tensor, anchor_points: torch.Tensor) -> torch.Tensor:
    """
    Converts the edge distances (l, t, r, b) from each anchor point into a box (x1, y1, x2, y2).

    Inputs:
        - distances (Tensor): Shape (..., 4) as (l, t, r, b).
        - anchor_points (Tensor): Shape (..., 2) as (a_x, a_y).
    Outputs:
        - boxes (Tensor): Shape (..., 4) as (a_x - l, a_y - t, a_x + r, a_y + b), in the same units as the inputs.
    """
    left_top, right_bottom = distances.chunk(2, dim=-1) # (l, t) and (r, b)
    return torch.cat((anchor_points - left_top, anchor_points + right_bottom), dim=-1)

# -------------------- YOLO_Project.ipynb, cell 41 --------------------
def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Computes the IoU between every box in boxes1 and every box in boxes2.

    Inputs:
        - boxes1 (Tensor): Shape (N, 4) as (x1, y1, x2, y2).
        - boxes2 (Tensor): Shape (M, 4) as (x1, y1, x2, y2).
        - eps (float): Small number that prevents division by zero.
    Outputs:
        - iou (Tensor): Shape (N, M), where iou[i, j] is the IoU of boxes1[i] and boxes2[j].
    """
    # Area = width x height of each box.
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    # Intersection rectangle of every pair. [:, None] and [None, :] broadcast the boxes into an N x M grid.
    # Its top-left corner is the larger of the two top-left corners, its bottom-right the smaller of the two.
    top_left = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    # Width x height of the intersection; clamp(min=0) gives 0 when the boxes do not overlap.
    intersection = (bottom_right - top_left).clamp(min=0).prod(dim=-1)

    # IoU = intersection / union, where union = area1 + area2 - intersection.
    return intersection / (area1[:, None] + area2[None, :] - intersection + eps)


def complete_iou(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Computes CIoU = IoU - (centre-distance penalty) - alpha * v, element by element.
    The two inputs only need shapes that broadcast together, e.g. (M, 1, 4) and (1, A, 4) give an (M, A) result.

    Inputs:
        - boxes1 (Tensor): Shape (..., 4) as (x1, y1, x2, y2), box A.
        - boxes2 (Tensor): Shape (..., 4) as (x1, y1, x2, y2), box B.
        - eps (float): Small number that prevents division by zero.
    Outputs:
        - ciou (Tensor): Shape (...), at most 1 (higher is better; can be negative).
    """
    x1_a, y1_a, x2_a, y2_a = boxes1.unbind(dim=-1)
    x1_b, y1_b, x2_b, y2_b = boxes2.unbind(dim=-1)

    # Heights are clamped above 0 because they are divided by in the aspect-ratio term.
    width_a, height_a = x2_a - x1_a, (y2_a - y1_a).clamp(min=eps)
    width_b, height_b = x2_b - x1_b, (y2_b - y1_b).clamp(min=eps)

    # 1. Plain IoU
    intersection = (torch.minimum(x2_a, x2_b) - torch.maximum(x1_a, x1_b)).clamp(min=0) * (
        torch.minimum(y2_a, y2_b) - torch.maximum(y1_a, y1_b)
    ).clamp(min=0)
    union = width_a * height_a + width_b * height_b - intersection + eps
    iou = intersection / union

    # 2. Centre-distance penalty rho^2 / c^2
    # c^2: squared diagonal of the smallest rectangle that encloses both boxes.
    enclosing_width = torch.maximum(x2_a, x2_b) - torch.minimum(x1_a, x1_b)
    enclosing_height = torch.maximum(y2_a, y2_b) - torch.minimum(y1_a, y1_b)
    enclosing_diagonal_squared = enclosing_width**2 + enclosing_height**2 + eps

    # rho^2: squared distance between the two centres. Each centre is (x1 + x2) / 2,
    # so the difference is ((x1_b + x2_b) - (x1_a + x2_a)) / 2, and squaring it gives the / 4.
    centre_distance_squared = ((x1_b + x2_b - x1_a - x2_a) ** 2 + (y1_b + y2_b - y1_a - y2_a) ** 2) / 4

    # 3. Aspect-ratio penalty: v = (4 / pi^2) * (arctan(w_b / h_b) - arctan(w_a / h_a))^2
    aspect_ratio_term = (4 / math.pi**2) * (torch.atan(width_b / height_b) - torch.atan(width_a / height_a)) ** 2
    # alpha = v / ((1 - IoU) + v), treated as a constant weight (no gradient flows through it).
    with torch.no_grad():
        alpha = aspect_ratio_term / (aspect_ratio_term - iou + (1 + eps))

    return iou - (centre_distance_squared / enclosing_diagonal_squared + alpha * aspect_ratio_term)

# -------------------- YOLO_Project.ipynb, cell 43 --------------------
import torch.nn.functional as F


def pad_targets(
    targets: list[dict[str, torch.Tensor]], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Turns the list of target dicts (a different number of boxes per image) into fixed-size tensors.
    Images with fewer boxes than the maximum are padded with zero rows, which are marked False in gt_mask.

    Inputs:
        - targets (list of dict): One dict per image with 'boxes' (N, 4) and 'labels' (N,) with values 1 to 3.
        - device (torch.device): Device to create the tensors on.
    Outputs:
        - gt_labels (Tensor): Shape (B, M, 1), class index 0 to 2 (M = largest box count in the batch).
        - gt_boxes (Tensor): Shape (B, M, 4) as (x1, y1, x2, y2) in pixels.
        - gt_mask (Tensor): Shape (B, M, 1), True for real boxes and False for padding.
    """
    batch_size = len(targets)
    max_boxes = max((len(target["labels"]) for target in targets), default=0)

    # Start with all zeros (all padding), then fill in each image's real boxes.
    gt_labels = torch.zeros((batch_size, max_boxes, 1), device=device)
    gt_boxes = torch.zeros((batch_size, max_boxes, 4), device=device)
    gt_mask = torch.zeros((batch_size, max_boxes, 1), dtype=torch.bool, device=device)

    for image_index, target in enumerate(targets):
        num_boxes = len(target["labels"])
        # Shift the labels back from 1-3 to 0-2, the index of each class's output channel.
        gt_labels[image_index, :num_boxes, 0] = target["labels"].to(device).float() - 1
        gt_boxes[image_index, :num_boxes] = target["boxes"].to(device).float()
        gt_mask[image_index, :num_boxes] = True

    return gt_labels, gt_boxes, gt_mask


class TaskAlignedAssigner(nn.Module):
    """
    Task-Aligned Assigner: decides which anchor points are responsible for (positive for) each ground-truth box,
    and builds the soft targets used by the losses. Follows steps 1 to 5 in the markdown above.

    Shapes used below: B = batch size, A = 8400 anchor points, M = boxes per image (after padding), C = 3 classes.
    """
    def __init__(
        self,
        num_classes: int = 3,
        top_k: int = 10,
        alpha: float = 0.5,
        beta: float = 6.0,
        eps: float = 1e-9,
    ):
        """
        Inputs:
            - num_classes (int): Number of classes (C).
            - top_k (int): Maximum number of positive anchors per ground-truth box (k).
            - alpha (float): Exponent of the class score s in t = s^alpha * u^beta.
            - beta (float): Exponent of the CIoU u in t = s^alpha * u^beta.
            - eps (float): Small number that prevents division by zero.
        Outputs: None
        """
        super().__init__()
        self.num_classes = num_classes
        self.top_k = top_k
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    # The assigner only chooses targets and is not trained, so no gradients are needed.
    @torch.no_grad()
    def forward(
        self,
        pred_scores: torch.Tensor,
        pred_boxes: torch.Tensor,
        anchor_points: torch.Tensor,
        gt_labels: torch.Tensor,
        gt_boxes: torch.Tensor,
        gt_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Inputs:
            - pred_scores (Tensor): Shape (B, A, C), predicted class probabilities (after sigmoid).
            - pred_boxes (Tensor): Shape (B, A, 4), predicted boxes in pixels.
            - anchor_points (Tensor): Shape (A, 2), anchor points in pixels.
            - gt_labels, gt_boxes, gt_mask (Tensor): Outputs of pad_targets.
        Outputs:
            - target_labels (Tensor): Shape (B, A), class index assigned to each anchor.
            - target_boxes (Tensor): Shape (B, A, 4), ground-truth box assigned to each anchor.
            - target_scores (Tensor): Shape (B, A, C), soft class targets (0 for background anchors).
            - foreground_mask (Tensor): Shape (B, A), True for positive anchors.
            - target_gt_index (Tensor): Shape (B, A), index of the assigned ground-truth box.
        """
        batch_size, num_anchors, _ = pred_scores.shape
        device = pred_scores.device

        # No boxes in the whole batch: every anchor is background, so return all-zero targets.
        if gt_boxes.shape[1] == 0:
            return (
                torch.zeros((batch_size, num_anchors), dtype=torch.long, device=device),
                torch.zeros_like(pred_boxes),
                torch.zeros_like(pred_scores),
                torch.zeros((batch_size, num_anchors), dtype=torch.bool, device=device),
                torch.zeros((batch_size, num_anchors), dtype=torch.long, device=device),
            )

        gt_labels = gt_labels.long().squeeze(-1) # (B, M, 1) -> (B, M)
        gt_mask = gt_mask.bool()

        # Step 1. Candidates: anchors whose centre lies inside a real (non-padding) box. Shape (B, M, A).
        candidate_mask = self._anchors_inside_boxes(anchor_points, gt_boxes) & gt_mask
        # Step 2. Alignment metric t = s^alpha * u^beta for every (box, anchor) pair.
        align_metric, overlaps = self._alignment_metric(pred_scores, pred_boxes, gt_labels, gt_boxes, candidate_mask)
        # Step 3. Top-k: the k anchors with the highest t for each box (they must also be candidates).
        top_k_mask = self._select_top_k(align_metric, gt_mask)
        positive_mask = top_k_mask & candidate_mask

        # Step 4. Conflicts: an anchor chosen by several boxes keeps only the box it overlaps most.
        positive_mask, target_gt_index, foreground_mask = self._resolve_conflicts(positive_mask, overlaps)
        # Look up the label and box of the ground truth assigned to each anchor.
        target_labels, target_boxes, target_scores = self._gather_targets(
            gt_labels, gt_boxes, target_gt_index, foreground_mask
        )
        # Step 5. Soft targets: scale the one-hot class target by t / max(t) * max(u).
        target_scores = target_scores * self._normalised_alignment(align_metric, overlaps, positive_mask)

        return target_labels, target_boxes, target_scores, foreground_mask, target_gt_index

    def _anchors_inside_boxes(self, anchor_points: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
        """
        Step 1: checks which anchor points lie strictly inside each ground-truth box.
        Inputs: anchor_points (A, 2), gt_boxes (B, M, 4). Output: mask (B, M, A).
        """
        # Split each box into its top-left (x1, y1) and bottom-right (x2, y2) corners, shape (B, M, 1, 2).
        top_left, bottom_right = gt_boxes.unsqueeze(2).chunk(2, dim=-1)
        # Distances from the anchor to the 4 box edges: (left, top, right, bottom). All positive = inside.
        deltas = torch.cat((anchor_points - top_left, bottom_right - anchor_points), dim=-1)
        return deltas.amin(dim=-1) > self.eps

    def _alignment_metric(
        self,
        pred_scores: torch.Tensor,
        pred_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
        gt_boxes: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Step 2: computes t = s^alpha * u^beta for every (box, anchor) pair. Non-candidates get 0.
        Outputs:
            - align_metric (Tensor): Shape (B, M, A), t.
            - overlaps (Tensor): Shape (B, M, A), u = CIoU clamped at 0.
        """
        num_anchors = pred_scores.shape[1]
        # s: each anchor's predicted probability for the class of each ground-truth box.
        # gather picks, for each box m, the score in channel gt_labels[m]. Shape (B, M, A).
        class_index = gt_labels.unsqueeze(-1).expand(-1, -1, num_anchors)
        class_scores = pred_scores.permute(0, 2, 1).gather(1, class_index)

        # u: CIoU between each ground-truth box (B, M, 1, 4) and each predicted box (B, 1, A, 4) -> (B, M, A).
        overlaps = complete_iou(gt_boxes.unsqueeze(2), pred_boxes.unsqueeze(1)).clamp(min=0)
        overlaps = torch.where(candidate_mask, overlaps, torch.zeros_like(overlaps))

        align_metric = class_scores.pow(self.alpha) * overlaps.pow(self.beta)
        align_metric = torch.where(candidate_mask, align_metric, torch.zeros_like(align_metric))
        return align_metric, overlaps

    def _select_top_k(self, align_metric: torch.Tensor, gt_mask: torch.Tensor) -> torch.Tensor:
        """
        Step 3: marks the k anchors with the highest t for each ground-truth box.
        Inputs: align_metric (B, M, A), gt_mask (B, M, 1). Output: mask (B, M, A).
        """
        top_k_indices = align_metric.topk(self.top_k, dim=-1).indices # (B, M, k)
        # Turn the indices into a True/False mask over all A anchors.
        top_k_mask = torch.zeros_like(align_metric, dtype=torch.bool)
        top_k_mask.scatter_(-1, top_k_indices, True)
        # Padding rows (not real boxes) get no positives.
        return top_k_mask & gt_mask

    def _resolve_conflicts(
        self, positive_mask: torch.Tensor, overlaps: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Step 4: an anchor that is positive for more than one box is kept only for the box with the highest CIoU.
        Outputs:
            - positive_mask (Tensor): Shape (B, M, A), each anchor now positive for at most one box.
            - target_gt_index (Tensor): Shape (B, A), the box assigned to each anchor (0 for background anchors).
            - foreground_mask (Tensor): Shape (B, A), True for positive anchors.
        """
        # Anchors that were chosen by more than one box.
        assigned_to_many = (positive_mask.sum(dim=1, keepdim=True) > 1).expand_as(positive_mask)
        # For every anchor, the box it overlaps most, as a one-hot mask over the M boxes.
        best_gt_index = overlaps.argmax(dim=1, keepdim=True)
        best_gt_mask = torch.zeros_like(positive_mask).scatter_(1, best_gt_index, True)
        # Replace the multiple assignments with the single best box.
        positive_mask = torch.where(assigned_to_many, best_gt_mask, positive_mask)

        foreground_mask = positive_mask.any(dim=1)
        target_gt_index = positive_mask.float().argmax(dim=1)
        return positive_mask, target_gt_index, foreground_mask

    def _gather_targets(
        self,
        gt_labels: torch.Tensor,
        gt_boxes: torch.Tensor,
        target_gt_index: torch.Tensor,
        foreground_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Looks up the label and box of the ground truth assigned to each anchor.
        Outputs:
            - target_labels (Tensor): Shape (B, A).
            - target_boxes (Tensor): Shape (B, A, 4).
            - target_scores (Tensor): Shape (B, A, C), one-hot class, all zeros for background anchors.
        """
        # batch_index (B, 1) and target_gt_index (B, A) together select gt_labels[b, target_gt_index[b, a]].
        batch_index = torch.arange(gt_labels.shape[0], device=gt_labels.device).unsqueeze(-1)
        target_labels = gt_labels[batch_index, target_gt_index]
        target_boxes = gt_boxes[batch_index, target_gt_index]
        # One-hot class vector, multiplied by 0 for background anchors.
        target_scores = F.one_hot(target_labels, self.num_classes) * foreground_mask.unsqueeze(-1)
        return target_labels, target_boxes, target_scores

    def _normalised_alignment(
        self, align_metric: torch.Tensor, overlaps: torch.Tensor, positive_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Step 5: the soft target t_hat = t / max(t) * max(u), with both maxima taken over each box's positives.
        Output: t_hat (Tensor), shape (B, A, 1), 0 for background anchors.
        """
        # Keep only the positive pairs.
        align_metric = align_metric * positive_mask
        overlaps = overlaps * positive_mask
        # Largest t and largest u of each box (over its anchors). Shape (B, M, 1).
        max_align_per_gt = align_metric.amax(dim=-1, keepdim=True)
        max_overlap_per_gt = overlaps.amax(dim=-1, keepdim=True)
        normalised = align_metric * max_overlap_per_gt / (max_align_per_gt + self.eps)
        # Each anchor belongs to at most one box, so taking the max over boxes picks that box's value.
        return normalised.amax(dim=1).unsqueeze(-1)

# -------------------- YOLO_Project.ipynb, cell 48 --------------------
def boxes_to_distances(anchor_points: torch.Tensor, boxes: torch.Tensor, reg_max: int = 16) -> torch.Tensor:
    """
    The reverse of distances_to_boxes: converts each target box into the 4 distances (l, t, r, b)
    from its anchor point to the box edges. These are the targets of the DFL.

    Inputs:
        - anchor_points (Tensor): Shape (A, 2), in grid units.
        - boxes (Tensor): Shape (B, A, 4) as (x1, y1, x2, y2), in grid units.
        - reg_max (int): Number of DFL bins (16).
    Outputs:
        - distances (Tensor): Shape (B, A, 4), clamped to [0, 14.99] so that the right bin y_r <= 15 always exists.
    """
    top_left_corner, bottom_right_corner = boxes.chunk(2, dim=-1)
    # l = a_x - x1, t = a_y - y1, r = x2 - a_x, b = y2 - a_y
    distances = torch.cat((anchor_points - top_left_corner, bottom_right_corner - anchor_points), dim=-1)
    return distances.clamp(0, reg_max - 1 - 0.01)


def distribution_focal_loss(pred_distributions: torch.Tensor, target_distances: torch.Tensor) -> torch.Tensor:
    """
    DFL: a cross-entropy that puts probability on the two bins next to each target distance y,
    DFL(y) = -[(y_r - y) * log p(y_l) + (y - y_l) * log p(y_r)].

    Inputs:
        - pred_distributions (Tensor): Shape (P, 4, 16), logits of the P positive anchors.
        - target_distances (Tensor): Shape (P, 4), target distances y in grid units.
    Outputs:
        - dfl (Tensor): Shape (P,), the loss of each anchor, averaged over its 4 edges.
    """
    # The two bins either side of y, e.g. y = 3.7 -> y_l = 3 and y_r = 4.
    left_bin = target_distances.long()
    right_bin = left_bin + 1
    # The closer bin gets the larger weight, e.g. y = 3.7 -> weights 0.3 (bin 3) and 0.7 (bin 4).
    left_weight = right_bin - target_distances
    right_weight = 1 - left_weight

    # Log-probability of every bin, then pick out the two bins we need with gather.
    log_probabilities = F.log_softmax(pred_distributions, dim=-1)
    left_log_probability = log_probabilities.gather(-1, left_bin.unsqueeze(-1)).squeeze(-1)
    right_log_probability = log_probabilities.gather(-1, right_bin.unsqueeze(-1)).squeeze(-1)

    return -(left_log_probability * left_weight + right_log_probability * right_weight).mean(dim=-1)


def bbox_loss(
    pred_distributions: torch.Tensor,
    pred_boxes: torch.Tensor,
    anchor_points: torch.Tensor,
    target_boxes: torch.Tensor,
    target_scores: torch.Tensor,
    target_scores_sum: torch.Tensor,
    foreground_mask: torch.Tensor,
    reg_max: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes the CIoU loss and the DFL over the positive anchors, each weighted by the anchor's soft target.

    Inputs:
        - pred_distributions (Tensor): Shape (B, A, 64), DFL logits.
        - pred_boxes (Tensor): Shape (B, A, 4), decoded predicted boxes in grid units.
        - anchor_points (Tensor): Shape (A, 2), in grid units.
        - target_boxes (Tensor): Shape (B, A, 4), assigned ground-truth boxes in grid units.
        - target_scores (Tensor): Shape (B, A, 3), soft targets from the assigner.
        - target_scores_sum (Tensor): Sigma, the total soft target over the batch (at least 1).
        - foreground_mask (Tensor): Shape (B, A), True for positive anchors.
        - reg_max (int): Number of DFL bins (16).
    Outputs:
        - ciou_loss (Tensor): Scalar, L_box before its gain.
        - dfl_loss (Tensor): Scalar, L_dfl before its gain.
    """
    # Weight of each positive anchor = its soft target t_hat (the only non-zero entry of its one-hot row).
    weight = target_scores[foreground_mask].sum(dim=-1)

    # CIoU loss: (1 - CIoU) of each positive anchor, weighted, then divided by Sigma.
    ciou = complete_iou(pred_boxes[foreground_mask], target_boxes[foreground_mask])
    ciou_loss = ((1.0 - ciou) * weight).sum() / target_scores_sum

    # DFL: target distances of the positive anchors, and their logits reshaped to (P, 4 edges, 16 bins).
    target_distances = boxes_to_distances(anchor_points, target_boxes, reg_max)[foreground_mask]
    positive_distributions = pred_distributions[foreground_mask].unflatten(-1, (4, reg_max))
    dfl = distribution_focal_loss(positive_distributions, target_distances)
    dfl_loss = (dfl * weight).sum() / target_scores_sum

    return ciou_loss, dfl_loss


class YOLOv8Loss(nn.Module):
    """
    The full YOLOv8 training loss: L = 7.5 * L_box + 0.5 * L_cls + 1.5 * L_dfl.
    """
    def __init__(
        self,
        num_classes: int = 3,
        reg_max: int = 16,
        strides: tuple[int, int, int] = (8, 16, 32),
        box_gain: float = 7.5,
        cls_gain: float = 0.5,
        dfl_gain: float = 1.5,
    ):
        """
        Inputs:
            - num_classes (int): Number of classes (3).
            - reg_max (int): Number of DFL bins (16).
            - strides (tuple of int): Downsampling factor of each level.
            - box_gain, cls_gain, dfl_gain (float): Weight of each loss (YOLOv8's defaults).
        Outputs: None
        """
        super().__init__()
        self.reg_max = reg_max
        self.strides = strides
        self.box_gain = box_gain
        self.cls_gain = cls_gain
        self.dfl_gain = dfl_gain
        self.assigner = TaskAlignedAssigner(num_classes=num_classes)
        # BCEWithLogitsLoss applies the sigmoid itself, so it takes the raw logits.
        # reduction="none" keeps one loss value per anchor and class, so we can sum and normalise them ourselves.
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(
        self,
        features: tuple[torch.Tensor, ...],
        box_distributions: torch.Tensor,
        cls_logits: torch.Tensor,
        targets: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        """
        Inputs:
            - features (tuple of Tensor): (P3, P4, P5), used to create the anchor points.
            - box_distributions (Tensor): Shape (B, 8400, 64), from the head.
            - cls_logits (Tensor): Shape (B, 8400, 3), from the head.
            - targets (list of dict): Ground truth of each image.
        Outputs:
            - losses (dict): {"loss_box", "loss_cls", "loss_dfl"}, each a scalar already multiplied by its gain.
        """
        # 1. Anchor points (grid units), padded ground truth (pixels) and decoded predicted boxes (grid units)
        anchor_points, stride_tensor = make_anchor_points(features, self.strides)
        gt_labels, gt_boxes, gt_mask = pad_targets(targets, cls_logits.device)

        pred_boxes = distances_to_boxes(decode_distribution(box_distributions, self.reg_max), anchor_points)

        # 2. Label assignment. The assigner works in pixels, so the boxes and anchor points are multiplied by the stride.
        # .detach() makes sure no gradient flows through the assignment.
        _, target_boxes, target_scores, foreground_mask, _ = self.assigner(
            cls_logits.detach().sigmoid(),
            pred_boxes.detach() * stride_tensor,
            anchor_points * stride_tensor,
            gt_labels,
            gt_boxes,
            gt_mask,
        )
        # Sigma = sum of all soft targets, at least 1 to prevent division by zero.
        target_scores_sum = target_scores.sum().clamp(min=1)

        # 3. Classification loss: BCE over all anchors and all classes, divided by Sigma
        cls_loss = self.bce(cls_logits, target_scores.to(cls_logits.dtype)).sum() / target_scores_sum

        # 4. Box losses (CIoU and DFL) over the positive anchors.
        # The target boxes are divided by the stride to convert them from pixels to grid units.
        ciou_loss, dfl_loss = bbox_loss(
            box_distributions,
            pred_boxes,
            anchor_points,
            target_boxes / stride_tensor,
            target_scores,
            target_scores_sum,
            foreground_mask,
            self.reg_max,
        )

        # 5. Multiply each loss by its gain
        return {
            "loss_box": ciou_loss * self.box_gain,
            "loss_cls": cls_loss * self.cls_gain,
            "loss_dfl": dfl_loss * self.dfl_gain,
        }

# -------------------- YOLO_Project.ipynb, cell 53 --------------------
# --- Non-Maximum Suppression (NMS) ---
def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float, max_keep: int | None = None) -> torch.Tensor:
    """
    Removes duplicate boxes: keeps the highest-scoring box, removes every box that overlaps it too much, and repeats.

    Inputs:
        - boxes (Tensor): Shape (N, 4) as (x1, y1, x2, y2).
        - scores (Tensor): Shape (N,), confidence of each box.
        - iou_threshold (float): Boxes with IoU above this with a kept box are removed.
        - max_keep (int or None): Stop after keeping this many boxes (None = no limit).
    Outputs:
        - keep (Tensor): Indices of the kept boxes, highest score first.
    """
    # 1. Sort the box indices by score, highest first
    order = scores.argsort(descending=True)
    keep = []

    while order.numel() > 0 and (max_keep is None or len(keep) < max_keep):
        # 2. Keep the highest-scoring remaining box
        best = order[0]
        keep.append(best)
        # 3. Remove the remaining boxes that overlap it by more than the threshold, then repeat
        overlaps = box_iou(boxes[best].unsqueeze(0), boxes[order[1:]]).squeeze(0)
        order = order[1:][overlaps <= iou_threshold]

    # No boxes were kept: return an empty index tensor.
    if not keep:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    return torch.stack(keep)


def batched_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    iou_threshold: float,
    max_keep: int | None = None
) -> torch.Tensor:
    """
    NMS done separately for each class, in a single pass: a box can only remove boxes of its own class.

    Inputs:
        - boxes (Tensor): Shape (N, 4).
        - scores (Tensor): Shape (N,).
        - labels (Tensor): Shape (N,), class of each box.
        - iou_threshold (float): IoU threshold of the NMS.
        - max_keep (int or None): Maximum number of boxes to keep.
    Outputs:
        - keep (Tensor): Indices of the kept boxes, highest score first.
    """
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    # Move each class's boxes far away from the other classes (by class x (largest coordinate + 1)),
    # so boxes of different classes can never overlap, and one NMS pass handles all classes.
    offsets = labels.to(boxes.dtype) * (boxes.max() + 1)
    return nms(boxes + offsets.unsqueeze(-1), scores, iou_threshold, max_keep)


# --- Post-processing ---
def postprocess(
    box_distributions: torch.Tensor,
    cls_logits: torch.Tensor,
    anchor_points: torch.Tensor,
    stride_tensor: torch.Tensor,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.7,
    max_detections: int = 300,
    image_size: int = 640,
    reg_max: int = 16
) -> list[dict[str, torch.Tensor]]:
    """
    Turns the raw head outputs into the final detections of each image.

    Inputs:
        - box_distributions (Tensor): Shape (B, 8400, 64), from the head.
        - cls_logits (Tensor): Shape (B, 8400, 3), from the head.
        - anchor_points (Tensor): Shape (8400, 2), in grid units.
        - stride_tensor (Tensor): Shape (8400, 1).
        - conf_threshold (float): Detections with confidence at or below this are discarded.
        - iou_threshold (float): IoU threshold of the NMS.
        - max_detections (int): Maximum number of detections per image.
        - image_size (int): Boxes are clipped to [0, image_size].
        - reg_max (int): Number of DFL bins.
    Outputs:
        - detections (list of dict): One dict per image with 'boxes' (K, 4) in letterboxed pixels,
                                     'scores' (K,) and 'labels' (K,) with values 1 to 3.
    """
    # 1. Decode every anchor's box into pixels and clip it to the image
    boxes = distances_to_boxes(decode_distribution(box_distributions, reg_max), anchor_points) * stride_tensor
    boxes = boxes.clamp(0, image_size)
    # 2. Confidence = the highest class probability, and the label = that class
    scores, labels = cls_logits.sigmoid().max(dim=-1)

    detections = []
    for image_boxes, image_scores, image_labels in zip(boxes, scores, labels):
        # 3. Discard the low-confidence anchors
        confident = image_scores > conf_threshold
        image_boxes = image_boxes[confident]
        image_scores = image_scores[confident]
        image_labels = image_labels[confident]

        # 4. Remove duplicates of the same object with per-class NMS
        keep = batched_nms(image_boxes, image_scores, image_labels, iou_threshold, max_detections)
        detections.append(
            {
                "boxes": image_boxes[keep],
                "scores": image_scores[keep],
                "labels": image_labels[keep] + 1 # Back from 0-2 to 1-3 (0 = background)
            }
        )

    return detections


# --- Full Model ---
class YOLOv8ResNet50(nn.Module):
    """
    The complete detector: ResNet-50 backbone + PAN-FPN neck + decoupled head, with the loss and post-processing.
    Same interface as torchvision's Faster R-CNN:
        - model.train(): model(images, targets) returns the loss dict.
        - model.eval():  model(images) returns one detection dict per image.
    """
    def __init__(
        self,
        num_classes: int = 3,
        reg_max: int = 16,
        strides: tuple[int, int, int] = (8, 16, 32),
        pretrained_backbone: bool = True,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.7
    ):
        """
        Inputs:
            - num_classes (int): Number of classes (3).
            - reg_max (int): Number of DFL bins (16).
            - strides (tuple of int): Downsampling factor of each level.
            - pretrained_backbone (bool): If True, the backbone starts from ImageNet weights.
            - conf_threshold (float): Confidence threshold used in eval mode.
            - iou_threshold (float): NMS IoU threshold used in eval mode.
        Outputs: None
        """
        super().__init__()
        self.reg_max = reg_max
        self.strides = strides
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        self.backbone = ResNet50Backbone(pretrained=pretrained_backbone)
        self.neck = PANFPN(in_channels=ResNet50Backbone.out_channels[1:]) # C3, C4, C5 channels only
        self.head = DecoupledHead(num_classes=num_classes, reg_max=reg_max, strides=strides)
        self.loss = YOLOv8Loss(num_classes=num_classes, reg_max=reg_max, strides=strides)

    def forward(
        self, images: torch.Tensor, targets: list[dict[str, torch.Tensor]] | None = None
    ) -> dict[str, torch.Tensor] | list[dict[str, torch.Tensor]]:
        """
        Inputs:
            - images (Tensor): Shape (B, 3, 640, 640), values in [0, 1].
            - targets (list of dict or None): Ground truth, needed in training mode only.
        Outputs:
            - Training mode: dict {"loss_box", "loss_cls", "loss_dfl"}.
            - Eval mode: list of detection dicts, one per image (see postprocess).
        """
        # Forward pass: backbone -> neck -> head (C2 is not used)
        _, c3, c4, c5 = self.backbone(images)
        features = self.neck(c3, c4, c5)
        box_distributions, cls_logits = self.head(features)

        if self.training:
            # Training uses mixed precision (float16) for speed, but the loss is computed in float32,
            # because float16 is not precise enough for the logs and small values inside the loss.
            with torch.autocast(device_type=images.device.type, enabled=False):
                return self.loss(features, box_distributions.float(), cls_logits.float(), targets)

        # Eval mode: decode the predictions into final detections
        anchor_points, stride_tensor = make_anchor_points(features, self.strides)
        return postprocess(
            box_distributions,
            cls_logits,
            anchor_points,
            stride_tensor,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            image_size=images.shape[-1],
            reg_max=self.reg_max
        )

# -------------------- YOLO_Project.ipynb, cell 57 --------------------
IOU_THRESHOLDS = np.round(np.linspace(0.5, 0.95, 10), 2) # 0.5, 0.55, ..., 0.95 (index 0 is IoU 0.5)
RECALL_POINTS = np.linspace(0, 1, 101) # COCO's 101 recall levels: 0, 0.01, ..., 1


def match_detections(
    det_boxes: torch.Tensor,
    det_scores: torch.Tensor,
    gt_boxes: torch.Tensor,
    iou_thresholds: np.ndarray = IOU_THRESHOLDS
) -> tuple[np.ndarray, np.ndarray]:
    """
    Marks each detection of one class in one image as a true positive (matched) or false positive,
    at every IoU threshold.

    Inputs:
        - det_boxes (Tensor): Shape (D, 4), detections of this class.
        - det_scores (Tensor): Shape (D,), their confidences.
        - gt_boxes (Tensor): Shape (G, 4), ground-truth boxes of this class.
        - iou_thresholds (np.ndarray): Shape (T,), the IoU thresholds.
    Outputs:
        - scores (np.ndarray): Shape (D,), the detection scores sorted from highest to lowest.
        - matched (np.ndarray): Shape (T, D), True where the detection is a true positive at that threshold.
    """
    # Sort the detections by score, highest first. "mergesort" keeps equal scores in their original order.
    order = np.argsort(-det_scores.numpy(), kind="mergesort")
    scores = det_scores.numpy()[order]
    matched = np.zeros((len(iou_thresholds), len(order)), dtype=bool)
    # No detections, or no ground truth (then every detection is a false positive).
    if len(order) == 0 or len(gt_boxes) == 0:
        return scores, matched

    # IoU of every (detection, ground truth) pair, shape (D, G).
    ious = box_iou(det_boxes[order], gt_boxes).numpy()
    for t, iou_threshold in enumerate(iou_thresholds):
        # Each ground-truth box can be matched only once.
        gt_taken = np.zeros(len(gt_boxes), dtype=bool)
        for d in range(len(order)):
            # Ground truths that are already taken get IoU -1, so they can never be chosen again.
            available = np.where(gt_taken, -1.0, ious[d])
            best = available.argmax()
            # Match the detection to the free ground truth it overlaps most, if the IoU is high enough.
            if available[best] >= iou_threshold:
                gt_taken[best] = True
                matched[t, d] = True
    return scores, matched


def average_precision(scores: np.ndarray, matched: np.ndarray, num_gt: int) -> float:
    """
    COCO 101-point average precision of one class at one IoU threshold.

    Inputs:
        - scores (np.ndarray): Shape (D,), scores of all detections of this class over the dataset.
        - matched (np.ndarray): Shape (D,), True for true positives.
        - num_gt (int): Number of ground-truth boxes of this class over the dataset.
    Outputs:
        - ap (float): Average precision in [0, 1], or NaN if the class has no ground truth.
    """
    # AP is undefined without ground truth; without detections nothing is found, so AP = 0.
    if num_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0

    # 1. Sort all detections by score and count the TPs and FPs after each one
    order = np.argsort(-scores, kind="mergesort")
    true_positives = np.cumsum(matched[order])
    false_positives = np.cumsum(~matched[order])
    recall = true_positives / num_gt
    precision = true_positives / (true_positives + false_positives)

    # 2. Interpolation: make precision non-increasing by taking the running maximum from the right
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    # 3. For each of the 101 recall levels, find the first point on the curve that reaches it,
    #    and read the precision there. Recall levels that are never reached get precision 0.
    indices = np.searchsorted(recall, RECALL_POINTS, side="left")
    sampled = np.where(indices < len(precision), precision[np.minimum(indices, len(precision) - 1)], 0.0)
    # 4. AP = the mean of the 101 sampled precisions
    return float(sampled.mean())


def mean_average_precision(
    detections: list[dict[str, torch.Tensor]],
    targets: list[dict[str, torch.Tensor]],
    num_classes: int = len(CLASS_NAMES)
) -> dict[str, float | list[float]]:
    """
    Computes mAP@0.5 and mAP@[.5:.95] over a dataset (COCO definition).

    Inputs:
        - detections (list of dict): One dict per image with 'boxes', 'scores', 'labels' (1 to 3).
        - targets (list of dict): One dict per image with 'boxes', 'labels' (1 to 3).
        - num_classes (int): Number of classes (3).
    Outputs:
        - metrics (dict): "mAP50", "mAP50_95", and the per-class lists "AP50_per_class", "AP50_95_per_class".
    """
    # AP of every class at every IoU threshold, shape (3 classes, 10 thresholds).
    ap = np.full((num_classes, len(IOU_THRESHOLDS)), np.nan)

    for class_index, class_id in enumerate(range(1, num_classes + 1)):
        # 1. Match this class's detections in every image, and collect the results over the dataset
        class_scores, class_matched, num_gt = [], [], 0
        for detection, target in zip(detections, targets):
            det_mask = detection["labels"] == class_id
            gt_boxes = target["boxes"][target["labels"] == class_id]
            scores, matched = match_detections(detection["boxes"][det_mask], detection["scores"][det_mask], gt_boxes)
            class_scores.append(scores)
            class_matched.append(matched)
            num_gt += len(gt_boxes)

        # 2. Compute the AP of this class at every IoU threshold
        scores = np.concatenate(class_scores)
        matched = np.concatenate(class_matched, axis=1)
        for t in range(len(IOU_THRESHOLDS)):
            ap[class_index, t] = average_precision(scores, matched[t], num_gt)

    # 3. Average over the classes (nanmean skips classes with no ground truth). Column 0 is IoU 0.5.
    return {
        "mAP50": float(np.nanmean(ap[:, 0])),
        "mAP50_95": float(np.nanmean(ap)),
        "AP50_per_class": ap[:, 0].tolist(),
        "AP50_95_per_class": ap.mean(axis=1).tolist()
    }


# No training happens here, so gradients are not needed.
@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, conf_threshold: float = 0.001
) -> tuple[list[dict[str, torch.Tensor]], list[dict]]:
    """
    Runs the model in eval mode over a whole loader and collects the detections and targets.

    Inputs:
        - model (nn.Module): The detector.
        - loader (DataLoader): The images to run on.
        - conf_threshold (float): Confidence threshold to use (0.001 for mAP, so the full PR curve is kept).
    Outputs:
        - detections (list of dict): One detection dict per image, on the CPU.
        - targets (list of dict): One target dict per image.
    """
    model.eval()
    # Use the given threshold for now, and remember the model's own threshold to restore it afterwards.
    default_threshold, model.conf_threshold = model.conf_threshold, conf_threshold

    detections, targets = [], []
    for images, batch_targets in loader:
        # non_blocking=True lets the copy to the GPU overlap with other work (used with pin_memory=True).
        outputs = model(images.to(device, non_blocking=True))
        # Move the detections to the CPU, since the metric code uses NumPy.
        detections.extend({key: value.cpu() for key, value in output.items()} for output in outputs)
        targets.extend(batch_targets)

    model.conf_threshold = default_threshold
    return detections, targets

# -------------------- YOLO_Project.ipynb, cell 74 --------------------
# Candidate confidence thresholds for the operating threshold: 0.05, 0.06, ..., 0.95.
CONF_THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def scored_matches(
    detections: list[dict[str, torch.Tensor]], targets: list[dict[str, torch.Tensor]], iou_threshold: float = 0.5
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """
    Matches the detections to the ground truth once (at one IoU threshold), keeping every detection's score,
    so precision, recall and F1 can then be computed for any confidence threshold without running the model again.

    Inputs:
        - detections (list of dict): Detections of each image (from predict, confidence > 0.001).
        - targets (list of dict): Ground truth of each image.
        - iou_threshold (float): IoU needed for a match (0.5).
    Outputs:
        - per_class (list of tuples): For each class, (scores, matched, num_gt) over the whole dataset:
                                      scores and matched have one entry per detection; num_gt is the number of ground-truth boxes.
    """
    per_class = []
    for class_id in range(1, len(CLASS_NAMES) + 1):
        class_scores, class_matched, num_gt = [], [], 0
        for detection, target in zip(detections, targets):
            det_mask = detection["labels"] == class_id
            gt_boxes = target["boxes"][target["labels"] == class_id]
            # Reuse the mAP matching code with a single IoU threshold.
            scores, matched = match_detections(
                detection["boxes"][det_mask], detection["scores"][det_mask], gt_boxes, np.array([iou_threshold])
            )
            class_scores.append(scores)
            class_matched.append(matched[0]) # Row 0: the only IoU threshold
            num_gt += len(gt_boxes)
        per_class.append((np.concatenate(class_scores), np.concatenate(class_matched), num_gt))
    return per_class


def precision_recall_f1(per_class: list[tuple[np.ndarray, np.ndarray, int]], conf_threshold: float) -> list[dict]:
    """
    Computes TP, FP, FN, precision, recall and F1 when only detections above conf_threshold are kept.

    Inputs:
        - per_class (list of tuples): Output of scored_matches.
        - conf_threshold (float): Detections with a score at or below this are dropped.
    Outputs:
        - rows (list of dict): One dict per class, then a last "all classes" dict, each with
                               TP, FP, FN, precision, recall and F1.
    """
    counts = []
    for scores, matched, num_gt in per_class:
        # Keep only the confident detections.
        kept = matched[scores > conf_threshold]
        true_positives = int(kept.sum())
        # FP = kept detections that are not matched; FN = ground-truth boxes that are not found.
        counts.append((true_positives, int((~kept).sum()), num_gt - true_positives))
    # "All classes" row: add up TP, FP and FN over the classes (micro-average).
    counts.append(tuple(map(sum, zip(*counts))))

    # max(..., 1) prevents division by zero when a count is 0.
    return [
        {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1),
            "F1": 2 * tp / max(2 * tp + fp + fn, 1)
        }
        for tp, fp, fn in counts
    ]


def confusion_matrix(
    detections: list[dict[str, torch.Tensor]],
    targets: list[dict[str, torch.Tensor]],
    conf_threshold: float,
    iou_threshold: float = 0.5
) -> np.ndarray:
    """
    Builds the confusion matrix. Unlike the mAP matching, detections are matched to ground truth
    of ANY class, so a box in the right place with the wrong class is counted as a misclassification.

    Inputs:
        - detections (list of dict): Detections of each image.
        - targets (list of dict): Ground truth of each image.
        - conf_threshold (float): Detections at or below this score are ignored.
        - iou_threshold (float): IoU needed for a match (0.5).
    Outputs:
        - matrix (np.ndarray): Shape (4, 4). Rows: true class, columns: predicted class.
                               Index 3 is "background": its column holds missed components, its row false alarms.
    """
    background = len(CLASS_NAMES) # Index 3
    matrix = np.zeros((background + 1, background + 1), dtype=int)

    for detection, target in zip(detections, targets):
        # Keep the confident detections, sorted by score (highest first).
        keep = detection["scores"] > conf_threshold
        order = detection["scores"][keep].argsort(descending=True)
        det_boxes, det_labels = detection["boxes"][keep][order], detection["labels"][keep][order]
        gt_boxes, gt_labels = target["boxes"], target["labels"]
        gt_taken = np.zeros(len(gt_boxes), dtype=bool)
        # IoU of every (detection, ground truth) pair, or None if either list is empty.
        ious = box_iou(det_boxes, gt_boxes).numpy() if len(det_boxes) and len(gt_boxes) else None

        for d, det_label in enumerate(det_labels.tolist()):
            # Find the free ground truth this detection overlaps most (-1 = no match).
            best = -1
            if ious is not None:
                available = np.where(gt_taken, -1.0, ious[d])
                best = int(available.argmax()) if available.max() >= iou_threshold else -1
            if best >= 0:
                # Matched: count it under (true class, predicted class). Labels 1-3 -> indices 0-2.
                gt_taken[best] = True
                matrix[gt_labels[best] - 1, det_label - 1] += 1
            else:
                # Not matched: a false alarm (background row).
                matrix[background, det_label - 1] += 1

        # Ground-truth boxes that no detection matched: missed components (background column).
        for missed in np.flatnonzero(~gt_taken):
            matrix[gt_labels[missed] - 1, background] += 1

    return matrix


# No training happens here, so gradients are not needed.
@torch.no_grad()
def time_inference(model: nn.Module, image: torch.Tensor, runs: int = 100, warmup: int = 10) -> np.ndarray:
    """
    Measures the time of one forward pass (including NMS) on a single image.

    Inputs:
        - model (nn.Module): The detector.
        - image (Tensor): One image, shape (3, 640, 640).
        - runs (int): Number of timed passes.
        - warmup (int): Number of untimed passes first (so cuDNN's autotuning is not counted).
    Outputs:
        - timings (np.ndarray): Shape (runs,), time of each pass in milliseconds.
    """
    model.eval()
    batch = image.unsqueeze(0).to(device) # Add the batch dimension: (1, 3, 640, 640)
    for _ in range(warmup):
        model(batch)

    timings = []
    for _ in range(runs):
        # GPU calls return before the GPU has finished, so wait for the GPU before starting and stopping the timer.
        torch.cuda.synchronize()
        start = time.perf_counter()
        model(batch)
        torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
    return 1000 * np.array(timings) # Seconds -> milliseconds

# -------------------- YOLO_Project.ipynb, cell 82 --------------------
def count_components(labels: torch.Tensor) -> dict[str, int]:
    """
    Counts the boxes of each class.

    Inputs:
        - labels (Tensor): Shape (N,), labels 1 to 3.
    Outputs:
        - counts (dict): {"LED": ..., "Resistor": ..., "Capacitor": ...}.
    """
    return {name: int((labels == class_id).sum()) for class_id, name in enumerate(CLASS_NAMES, start=1)}


def inventory_flags(counts: dict[str, int], required: dict[str, int]) -> list[str]:
    """
    Compares the counts with the lab's required quantities and lists what is missing or in excess.

    Inputs:
        - counts (dict): Count of each class (from count_components).
        - required (dict): Required quantity of each class, e.g. {"LED": 2, "Resistor": 4, "Capacitor": 1}.
    Outputs:
        - flags (list of str): e.g. ["Resistor: 1 missing"], or an empty list if everything matches.
    """
    flags = []
    for name in CLASS_NAMES:
        # A class not on the list is required 0 times.
        difference = counts[name] - required.get(name, 0)
        if difference < 0:
            flags.append(f"{name}: {-difference} missing")
        elif difference > 0:
            flags.append(f"{name}: {difference} excess")
    return flags


def count_table(records: list[dict], conf_threshold: float | None = None) -> np.ndarray:
    """
    Counts the boxes of each class in every image.

    Inputs:
        - records (list of dict): Detections or targets, one dict per image.
        - conf_threshold (float or None): For detections, only boxes above this score are counted.
                                          None for targets (count every box).
    Outputs:
        - table (np.ndarray): Shape (num_images, 3), the count of each class in each image.
    """
    rows = []
    for record in records:
        labels = record["labels"] if conf_threshold is None else record["labels"][record["scores"] > conf_threshold]
        rows.append(list(count_components(labels).values()))
    return np.array(rows)


def counting_metrics(detections: list[dict], targets: list[dict], conf_threshold: float) -> dict:
    """
    Compares the predicted counts with the true counts over a dataset.

    Inputs:
        - detections (list of dict): Detections of each image.
        - targets (list of dict): Ground truth of each image.
        - conf_threshold (float): The counting threshold.
    Outputs:
        - metrics (dict): MAE and bias of each class, the summed MAE, and the exact inventory accuracy
                          (fraction of images where all three counts are exactly right).
    """
    # Count error of every (image, class): predicted - true. Shape (num_images, 3).
    errors = count_table(detections, conf_threshold) - count_table(targets)
    return {
        "MAE_per_class": np.abs(errors).mean(axis=0),
        "bias_per_class": errors.mean(axis=0), # Negative = under-counting, positive = over-counting
        "MAE_total": float(np.abs(errors).mean(axis=0).sum()),
        "exact_inventory_accuracy": float((errors == 0).all(axis=1).mean())
    }


def letterbox_to_original(boxes: torch.Tensor, scale: float, pad: tuple[int, int], original_size: tuple[int, int]) -> torch.Tensor:
    """
    Reverses the letterbox: maps boxes from the 640 x 640 image back to the original photo,
    x = (x' - p_x) / s and y = (y' - p_y) / s, then clips them to the photo.

    Inputs:
        - boxes (Tensor): Shape (N, 4) in letterboxed pixels.
        - scale (float): The letterbox resize factor s.
        - pad (tuple of int): The letterbox padding (p_x, p_y).
        - original_size (tuple of int): (width, height) of the original photo.
    Outputs:
        - boxes (Tensor): Shape (N, 4) in original photo pixels.
    """
    offset = torch.tensor([pad[0], pad[1], pad[0], pad[1]], dtype=boxes.dtype)
    limits = torch.tensor([*original_size, *original_size], dtype=boxes.dtype) # (W, H, W, H)
    return ((boxes - offset) / scale).clamp(min=torch.zeros(4, dtype=boxes.dtype), max=limits)


# No training happens here, so gradients are not needed.
@torch.no_grad()
def check_photo(model: nn.Module, image_path: str, required: dict[str, int], conf_threshold: float) -> dict:
    """
    Runs the full inventory check on one photo file: load, letterbox, detect, count and flag.
    This is the function a deployed tool or the GUI would call.

    Inputs:
        - model (nn.Module): The trained detector.
        - image_path (str): Path to the photo.
        - required (dict): Required quantity of each class.
        - conf_threshold (float): The counting threshold.
    Outputs:
        - result (dict): The photo, the boxes (in original photo pixels), labels, scores, counts and flags.
    """
    # 1. Load the photo (upright, RGB) and prepare it exactly like the dataset does
    photo = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    pixels, scale, pad = letterbox(photo)
    # (H, W, C) uint8 -> (1, C, H, W) float in [0, 1], with a batch dimension of 1
    image = torch.from_numpy(pixels).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)

    # 2. Detect, using the counting threshold for this call only
    model.eval()
    default_threshold, model.conf_threshold = model.conf_threshold, conf_threshold
    detection = {key: value.cpu() for key, value in model(image)[0].items()} # [0]: the only image in the batch
    model.conf_threshold = default_threshold

    # 3. Count, flag, and map the boxes back to the original photo
    counts = count_components(detection["labels"])
    return {
        "photo": photo,
        "boxes": letterbox_to_original(detection["boxes"], scale, pad, photo.size),
        "labels": detection["labels"],
        "scores": detection["scores"],
        "counts": counts,
        "flags": inventory_flags(counts, required)
    }
