import torch
from torch import nn

from src.yolo.anchors import make_anchor_points
from src.yolo.assigner import TaskAlignedAssigner
from src.yolo.bbox_loss import bbox_loss
from src.yolo.box_coder import distances_to_boxes
from src.yolo.dfl import decode_distribution
from src.yolo.targets import pad_targets


class YOLOv8Loss(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        reg_max: int = 16,
        strides: tuple[int, int, int] = (8, 16, 32),
        box_gain: float = 7.5,
        cls_gain: float = 0.5,
        dfl_gain: float = 1.5,
    ):
        super().__init__()
        self.reg_max = reg_max
        self.strides = strides
        self.box_gain = box_gain
        self.cls_gain = cls_gain
        self.dfl_gain = dfl_gain
        self.assigner = TaskAlignedAssigner(num_classes=num_classes)
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(
        self,
        features: tuple[torch.Tensor, ...],
        box_distributions: torch.Tensor,
        cls_logits: torch.Tensor,
        targets: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        anchor_points, stride_tensor = make_anchor_points(features, self.strides)
        gt_labels, gt_boxes, gt_mask = pad_targets(targets, cls_logits.device)

        pred_boxes = distances_to_boxes(decode_distribution(box_distributions, self.reg_max), anchor_points)

        _, target_boxes, target_scores, foreground_mask, _ = self.assigner(
            cls_logits.detach().sigmoid(),
            pred_boxes.detach() * stride_tensor,
            anchor_points * stride_tensor,
            gt_labels,
            gt_boxes,
            gt_mask,
        )
        target_scores_sum = target_scores.sum().clamp(min=1)

        cls_loss = self.bce(cls_logits, target_scores.to(cls_logits.dtype)).sum() / target_scores_sum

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

        return {
            "loss_box": ciou_loss * self.box_gain,
            "loss_cls": cls_loss * self.cls_gain,
            "loss_dfl": dfl_loss * self.dfl_gain,
        }
