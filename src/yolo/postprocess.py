import torch

from src.yolo.box_coder import distances_to_boxes
from src.yolo.dfl import decode_distribution
from src.yolo.nms import batched_nms


def postprocess(
    box_distributions: torch.Tensor,
    cls_logits: torch.Tensor,
    anchor_points: torch.Tensor,
    stride_tensor: torch.Tensor,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.7,
    max_detections: int = 300,
    image_size: int = 640,
    reg_max: int = 16,
) -> list[dict[str, torch.Tensor]]:
    boxes = distances_to_boxes(decode_distribution(box_distributions, reg_max), anchor_points) * stride_tensor
    boxes = boxes.clamp(0, image_size)
    scores, labels = cls_logits.sigmoid().max(dim=-1)

    detections = []
    for image_boxes, image_scores, image_labels in zip(boxes, scores, labels):
        confident = image_scores > conf_threshold
        image_boxes = image_boxes[confident]
        image_scores = image_scores[confident]
        image_labels = image_labels[confident]

        keep = batched_nms(image_boxes, image_scores, image_labels, iou_threshold)[:max_detections]
        detections.append(
            {
                "boxes": image_boxes[keep],
                "scores": image_scores[keep],
                "labels": image_labels[keep] + 1,
            }
        )

    return detections
