import math

import torch
from torch import nn

from src.yolo.conv import Conv

class DecoupledHead(nn.Module):
    def __init__(
        self,
        in_channels: tuple[int, int, int] = (128, 256, 512),
        num_classes: int = 3,
        reg_max: int = 16,
        strides: tuple[int, int, int] = (8, 16, 32),
        image_size: int = 640,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.reg_max = reg_max

        box_channels = max(16, in_channels[0] // 4, 4 * reg_max)
        cls_channels = max(in_channels[0], min(num_classes, 100))

        self.box_branches = nn.ModuleList(
            nn.Sequential(
                Conv(channels, box_channels, kernel_size=3),
                Conv(box_channels, box_channels, kernel_size=3),
                nn.Conv2d(box_channels, 4 * reg_max, kernel_size=1),
            )
            for channels in in_channels
        )
        
        self.cls_branches = nn.ModuleList(
            nn.Sequential(
                Conv(channels, cls_channels, kernel_size=3),
                Conv(cls_channels, cls_channels, kernel_size=3),
                nn.Conv2d(cls_channels, num_classes, kernel_size=1),
            )
            for channels in in_channels
        )

        self._init_biases(strides, image_size)

    def _init_biases(self, strides: tuple[int, int, int], image_size: int):
        for box_branch, cls_branch, stride in zip(self.box_branches, self.cls_branches, strides):
            nn.init.constant_(box_branch[-1].bias, 1.0)
            nn.init.constant_(cls_branch[-1].bias, math.log(5 / self.num_classes / (image_size / stride) ** 2))

    def forward(self, features: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        box_outputs = []
        cls_outputs = []
        for feature, box_branch, cls_branch in zip(features, self.box_branches, self.cls_branches):
            box_outputs.append(box_branch(feature).flatten(2))
            cls_outputs.append(cls_branch(feature).flatten(2))

        box_distributions = torch.cat(box_outputs, dim=2).permute(0, 2, 1)
        cls_logits = torch.cat(cls_outputs, dim=2).permute(0, 2, 1)
        return box_distributions, cls_logits