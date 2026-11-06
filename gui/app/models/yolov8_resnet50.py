"""
The custom YOLOv8-style detector with a ResNet-50 backbone, copied from YOLO_Project.ipynb.
Only the parts needed for inference are kept: the loss and the task-aligned assigner are left out.
"""

import math

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.ops import FrozenBatchNorm2d # BatchNorm with fixed (non-trainable) statistics and parameters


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
    The complete detector: ResNet-50 backbone + PAN-FPN neck + decoupled head, with the post-processing.
    model(images) returns one detection dict per image.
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
            - conf_threshold (float): Confidence threshold of the post-processing.
            - iou_threshold (float): NMS IoU threshold of the post-processing.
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

    def forward(self, images: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        """
        Inputs:
            - images (Tensor): Shape (B, 3, 640, 640), values in [0, 1].
        Outputs:
            - detections (list of dict): One detection dict per image (see postprocess).
        """
        # Forward pass: backbone -> neck -> head (C2 is not used)
        _, c3, c4, c5 = self.backbone(images)
        features = self.neck(c3, c4, c5)
        box_distributions, cls_logits = self.head(features)

        # Decode the predictions into final detections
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
