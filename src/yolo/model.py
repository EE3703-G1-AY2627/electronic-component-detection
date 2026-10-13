import torch
from torch import nn

from src.common.backbone import ResNet50Backbone
from src.yolo.anchors import make_anchor_points
from src.yolo.head import DecoupledHead
from src.yolo.loss import YOLOv8Loss
from src.yolo.neck import PANFPN
from src.yolo.postprocess import postprocess


class YOLOv8ResNet50(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        reg_max: int = 16,
        strides: tuple[int, int, int] = (8, 16, 32),
        pretrained_backbone: bool = True,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.7,
    ):
        super().__init__()
        self.reg_max = reg_max
        self.strides = strides
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        self.backbone = ResNet50Backbone(pretrained=pretrained_backbone)
        self.neck = PANFPN(in_channels=ResNet50Backbone.out_channels[1:])
        self.head = DecoupledHead(num_classes=num_classes, reg_max=reg_max, strides=strides)
        self.loss = YOLOv8Loss(num_classes=num_classes, reg_max=reg_max, strides=strides)

    def forward(
        self, images: torch.Tensor, targets: list[dict[str, torch.Tensor]] | None = None
    ) -> dict[str, torch.Tensor] | list[dict[str, torch.Tensor]]:
        _, c3, c4, c5 = self.backbone(images)
        features = self.neck(c3, c4, c5)
        box_distributions, cls_logits = self.head(features)

        if self.training:
            return self.loss(features, box_distributions, cls_logits, targets)

        anchor_points, stride_tensor = make_anchor_points(features, self.strides)
        return postprocess(
            box_distributions,
            cls_logits,
            anchor_points,
            stride_tensor,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            image_size=images.shape[-1],
            reg_max=self.reg_max,
        )
