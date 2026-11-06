import torch
from torch import nn

from src.yolo.c2f import C2f
from src.yolo.conv import Conv

class PANFPN(nn.Module):
    def __init__(
        self,
        in_channels: tuple[int, int, int] = (512, 1024, 2048),
        channels: tuple[int, int, int] = (128, 256, 512),
        num_bottlenecks: int = 1
    ):
        super().__init__()
        c3, c4, c5 = channels

        self.reduce_c3 = Conv(in_channels[0], c3, kernel_size=1)
        self.reduce_c4 = Conv(in_channels[1], c4, kernel_size=1)
        self.reduce_c5 = Conv(in_channels[2], c5, kernel_size=1)

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        self.top_down_p4 = C2f(c5 + c4, c4, num_bottlenecks)
        self.top_down_p3 = C2f(c4 + c3, c3, num_bottlenecks)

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
        p3 = self.reduce_c3(c3)
        p4 = self.reduce_c4(c4)
        p5 = self.reduce_c5(c5)

        top_down_p4 = self.top_down_p4(torch.cat([self.upsample(p5), p4], dim=1))
        out_p3 = self.top_down_p3(torch.cat([self.upsample(top_down_p4), p3], dim=1))

        out_p4 = self.bottom_up_p4(torch.cat([self.downsample_p3(out_p3), top_down_p4], dim=1))
        out_p5 = self.bottom_up_p5(torch.cat([self.downsample_p4(out_p4), p5], dim=1))

        return out_p3, out_p4, out_p5
