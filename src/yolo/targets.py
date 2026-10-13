import torch


def pad_targets(
    targets: list[dict[str, torch.Tensor]], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = len(targets)
    max_boxes = max((len(target["labels"]) for target in targets), default=0)

    gt_labels = torch.zeros((batch_size, max_boxes, 1), device=device)
    gt_boxes = torch.zeros((batch_size, max_boxes, 4), device=device)
    gt_mask = torch.zeros((batch_size, max_boxes, 1), dtype=torch.bool, device=device)

    for image_index, target in enumerate(targets):
        num_boxes = len(target["labels"])
        gt_labels[image_index, :num_boxes, 0] = target["labels"].to(device).float() - 1
        gt_boxes[image_index, :num_boxes] = target["boxes"].to(device).float()
        gt_mask[image_index, :num_boxes] = True

    return gt_labels, gt_boxes, gt_mask
