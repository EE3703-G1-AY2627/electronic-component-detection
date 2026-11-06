import torch


def decode_distribution(box_distributions: torch.Tensor, reg_max: int = 16) -> torch.Tensor:
    probabilities = box_distributions.unflatten(-1, (4, reg_max)).softmax(dim=-1)
    bins = torch.arange(reg_max, dtype=probabilities.dtype, device=probabilities.device)
    return probabilities @ bins
