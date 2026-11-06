import torch


def distances_to_boxes(distances: torch.Tensor, anchor_points: torch.Tensor) -> torch.Tensor:
    left_top, right_bottom = distances.chunk(2, dim=-1)
    top_left_corner = anchor_points - left_top
    bottom_right_corner = anchor_points + right_bottom
    return torch.cat((top_left_corner, bottom_right_corner), dim=-1)


def boxes_to_distances(anchor_points: torch.Tensor, boxes: torch.Tensor, reg_max: int = 16) -> torch.Tensor:
    top_left_corner, bottom_right_corner = boxes.chunk(2, dim=-1)
    distances = torch.cat((anchor_points - top_left_corner, bottom_right_corner - anchor_points), dim=-1)
    return distances.clamp(0, reg_max - 1 - 0.01)
