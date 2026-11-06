import math

import torch


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    top_left = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    bottom_right = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    intersection = (bottom_right - top_left).clamp(min=0).prod(dim=-1)

    return intersection / (area1[:, None] + area2[None, :] - intersection + eps)


def complete_iou(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    x1_a, y1_a, x2_a, y2_a = boxes1.unbind(dim=-1)
    x1_b, y1_b, x2_b, y2_b = boxes2.unbind(dim=-1)

    width_a, height_a = x2_a - x1_a, (y2_a - y1_a).clamp(min=eps)
    width_b, height_b = x2_b - x1_b, (y2_b - y1_b).clamp(min=eps)

    intersection = (torch.minimum(x2_a, x2_b) - torch.maximum(x1_a, x1_b)).clamp(min=0) * (
        torch.minimum(y2_a, y2_b) - torch.maximum(y1_a, y1_b)
    ).clamp(min=0)
    union = width_a * height_a + width_b * height_b - intersection + eps
    iou = intersection / union

    enclosing_width = torch.maximum(x2_a, x2_b) - torch.minimum(x1_a, x1_b)
    enclosing_height = torch.maximum(y2_a, y2_b) - torch.minimum(y1_a, y1_b)
    enclosing_diagonal_squared = enclosing_width**2 + enclosing_height**2 + eps

    centre_distance_squared = ((x1_b + x2_b - x1_a - x2_a) ** 2 + (y1_b + y2_b - y1_a - y2_a) ** 2) / 4

    aspect_ratio_term = (4 / math.pi**2) * (torch.atan(width_b / height_b) - torch.atan(width_a / height_a)) ** 2
    with torch.no_grad():
        alpha = aspect_ratio_term / (aspect_ratio_term - iou + (1 + eps))

    return iou - (centre_distance_squared / enclosing_diagonal_squared + alpha * aspect_ratio_term)
