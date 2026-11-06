import torch
import torch.nn.functional as F

from src.yolo.box_coder import boxes_to_distances
from src.yolo.iou import complete_iou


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
    weight = target_scores[foreground_mask].sum(dim=-1)

    ciou = complete_iou(pred_boxes[foreground_mask], target_boxes[foreground_mask])
    ciou_loss = ((1.0 - ciou) * weight).sum() / target_scores_sum

    target_distances = boxes_to_distances(anchor_points, target_boxes, reg_max)[foreground_mask]
    positive_distributions = pred_distributions[foreground_mask].unflatten(-1, (4, reg_max))
    dfl = distribution_focal_loss(positive_distributions, target_distances)
    dfl_loss = (dfl * weight).sum() / target_scores_sum

    return ciou_loss, dfl_loss


def distribution_focal_loss(pred_distributions: torch.Tensor, target_distances: torch.Tensor) -> torch.Tensor:
    left_bin = target_distances.long()
    right_bin = left_bin + 1
    left_weight = right_bin - target_distances
    right_weight = 1 - left_weight

    log_probabilities = F.log_softmax(pred_distributions, dim=-1)
    left_log_probability = log_probabilities.gather(-1, left_bin.unsqueeze(-1)).squeeze(-1)
    right_log_probability = log_probabilities.gather(-1, right_bin.unsqueeze(-1)).squeeze(-1)

    return -(left_log_probability * left_weight + right_log_probability * right_weight).mean(dim=-1)
