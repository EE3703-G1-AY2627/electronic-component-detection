import torch
from torch import nn

from src.yolo.conv import Conv

class Bottleneck(nn.Module):
    def __init__(self, channels: int, shortcut: bool = True):
        super().__init__()
        self.conv1 = Conv(channels, channels, kernel_size=3, stride=1)
        self.conv2 = Conv(channels, channels, kernel_size=3, stride=1)
        self.shortcut = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x))
        return x + out if self.shortcut else out