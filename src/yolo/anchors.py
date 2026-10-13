import torch


def make_anchor_points(
    features: tuple[torch.Tensor, ...],
    strides: tuple[int, ...] = (8, 16, 32),
    offset: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    anchor_points = []
    stride_tensor = []

    for feature, stride in zip(features, strides):
        _, _, height, width = feature.shape
        dtype, device = feature.dtype, feature.device

        xs = torch.arange(width, dtype=dtype, device=device) + offset
        ys = torch.arange(height, dtype=dtype, device=device) + offset
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

        anchor_points.append(torch.stack((grid_x, grid_y), dim=-1).view(-1, 2))
        stride_tensor.append(torch.full((height * width, 1), stride, dtype=dtype, device=device))

    return torch.cat(anchor_points), torch.cat(stride_tensor)
