"""Bilinear visual-prompt feature sampling in image pixel coordinates."""
from typing import Tuple
import torch
from torch.nn import functional as F


def _ensure_batched_points(points_xy: torch.Tensor, batch_size: int) -> torch.Tensor:
    if points_xy.ndim == 2:
        points_xy = points_xy.unsqueeze(0)
    if points_xy.ndim != 3 or points_xy.shape[0] != batch_size:
        raise ValueError("points_xy must have shape [N,2] or [B,N,2].")
    return points_xy


def sample_prompt_features(
    features: torch.Tensor,
    points_xy: torch.Tensor,
    *,
    image_size: Tuple[int, int],
) -> torch.Tensor:
    if features.ndim != 4:
        raise ValueError("features must have shape [B,C,H,W].")
    batch_size = features.shape[0]
    points_xy = _ensure_batched_points(points_xy, batch_size).to(features.dtype)
    image_h, image_w = image_size
    if image_h < 2 or image_w < 2:
        raise ValueError("image_size must be at least 2x2.")
    x = points_xy[..., 0].clamp(0, image_w - 1)
    y = points_xy[..., 1].clamp(0, image_h - 1)
    grid_x = x / (image_w - 1) * 2.0 - 1.0
    grid_y = y / (image_h - 1) * 2.0 - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(2)
    sampled = F.grid_sample(
        features,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled.squeeze(-1).permute(0, 2, 1).contiguous()
