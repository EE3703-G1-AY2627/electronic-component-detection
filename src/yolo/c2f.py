import torch
from torch import nn

from src.yolo.bottleneck import Bottleneck
from src.yolo.conv import Conv

class C2f(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_bottlenecks: int = 1, shortcut: bool = False):
        super().__init__()

        self.hidden_channels = out_channels // 2

        self.conv_in = Conv(
            in_channels=in_channels,
            out_channels=2*self.hidden_channels, 
            kernel_size=1
        )

        self.bottlenecks = nn.ModuleList(
            Bottleneck(
                channels=self.hidden_channels,
                shortcut=shortcut
            ) for _ in range(num_bottlenecks)
        )

        self.conv_out = Conv(
            in_channels=(2 + num_bottlenecks) * self.hidden_channels,
            out_channels=out_channels,
            kernel_size=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = list(self.conv_in(x).chunk(2, dim=1))

        for bottleneck in self.bottlenecks:
            outputs.append(bottleneck(outputs[-1]))

        return self.conv_out(torch.cat(outputs, dim=1))
