import torch
import torch.nn.functional as F
from torch import nn

from src.yolo.iou import complete_iou


class TaskAlignedAssigner(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        top_k: int = 10,
        alpha: float = 0.5,
        beta: float = 6.0,
        eps: float = 1e-9,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.top_k = top_k
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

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
        batch_size, num_anchors, _ = pred_scores.shape
        device = pred_scores.device

        if gt_boxes.shape[1] == 0:
            return (
                torch.zeros((batch_size, num_anchors), dtype=torch.long, device=device),
                torch.zeros_like(pred_boxes),
                torch.zeros_like(pred_scores),
                torch.zeros((batch_size, num_anchors), dtype=torch.bool, device=device),
                torch.zeros((batch_size, num_anchors), dtype=torch.long, device=device),
            )

        gt_labels = gt_labels.long().squeeze(-1)
        gt_mask = gt_mask.bool()

        candidate_mask = self._anchors_inside_boxes(anchor_points, gt_boxes) & gt_mask
        align_metric, overlaps = self._alignment_metric(pred_scores, pred_boxes, gt_labels, gt_boxes, candidate_mask)
        top_k_mask = self._select_top_k(align_metric, gt_mask)
        positive_mask = top_k_mask & candidate_mask

        positive_mask, target_gt_index, foreground_mask = self._resolve_conflicts(positive_mask, overlaps)
        target_labels, target_boxes, target_scores = self._gather_targets(
            gt_labels, gt_boxes, target_gt_index, foreground_mask
        )
        target_scores = target_scores * self._normalised_alignment(align_metric, overlaps, positive_mask)

        return target_labels, target_boxes, target_scores, foreground_mask, target_gt_index

    def _anchors_inside_boxes(self, anchor_points: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
        top_left, bottom_right = gt_boxes.unsqueeze(2).chunk(2, dim=-1)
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
        num_anchors = pred_scores.shape[1]
        class_index = gt_labels.unsqueeze(-1).expand(-1, -1, num_anchors)
        class_scores = pred_scores.permute(0, 2, 1).gather(1, class_index)

        overlaps = complete_iou(gt_boxes.unsqueeze(2), pred_boxes.unsqueeze(1)).clamp(min=0)
        overlaps = torch.where(candidate_mask, overlaps, torch.zeros_like(overlaps))

        align_metric = class_scores.pow(self.alpha) * overlaps.pow(self.beta)
        align_metric = torch.where(candidate_mask, align_metric, torch.zeros_like(align_metric))
        return align_metric, overlaps

    def _select_top_k(self, align_metric: torch.Tensor, gt_mask: torch.Tensor) -> torch.Tensor:
        top_k_indices = align_metric.topk(self.top_k, dim=-1).indices
        top_k_mask = torch.zeros_like(align_metric, dtype=torch.bool)
        top_k_mask.scatter_(-1, top_k_indices, True)
        return top_k_mask & gt_mask

    def _resolve_conflicts(
        self, positive_mask: torch.Tensor, overlaps: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assigned_to_many = (positive_mask.sum(dim=1, keepdim=True) > 1).expand_as(positive_mask)
        best_gt_index = overlaps.argmax(dim=1, keepdim=True)
        best_gt_mask = torch.zeros_like(positive_mask).scatter_(1, best_gt_index, True)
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
        batch_index = torch.arange(gt_labels.shape[0], device=gt_labels.device).unsqueeze(-1)
        target_labels = gt_labels[batch_index, target_gt_index]
        target_boxes = gt_boxes[batch_index, target_gt_index]
        target_scores = F.one_hot(target_labels, self.num_classes) * foreground_mask.unsqueeze(-1)
        return target_labels, target_boxes, target_scores

    def _normalised_alignment(
        self, align_metric: torch.Tensor, overlaps: torch.Tensor, positive_mask: torch.Tensor
    ) -> torch.Tensor:
        align_metric = align_metric * positive_mask
        overlaps = overlaps * positive_mask
        max_align_per_gt = align_metric.amax(dim=-1, keepdim=True)
        max_overlap_per_gt = overlaps.amax(dim=-1, keepdim=True)
        normalised = align_metric * max_overlap_per_gt / (max_align_per_gt + self.eps)
        return normalised.amax(dim=1).unsqueeze(-1)
