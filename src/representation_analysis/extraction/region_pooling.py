"""Geometry and area-weighted pooling for GQA bounding boxes on ViT patch tokens."""
from __future__ import annotations
import math
import torch


def transform_gqa_box(obj: dict, geo: dict, image_size: int = 336):
    """Return visible xyxy in crop pixels, visible fraction, and visible area.

    GQA boxes are (x, y, w, h) in original image coordinates. Resize
    dimensions and center-crop offsets MUST come from extraction metadata.
    """
    x, y, w, h = [obj[k] for k in ('x', 'y', 'w', 'h')]
    if any(isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(z)
           for z in (x, y, w, h)) or w <= 0 or h <= 0:
        raise ValueError(f'Invalid bbox: {x, y, w, h}')
    sx = geo['resized_width'] / geo['original_width']
    sy = geo['resized_height'] / geo['original_height']
    x1, y1 = x * sx - geo['crop_left'], y * sy - geo['crop_top']
    x2, y2 = (x + w) * sx - geo['crop_left'], (y + h) * sy - geo['crop_top']
    cx1, cy1 = max(0., min(float(image_size), x1)), max(0., min(float(image_size), y1))
    cx2, cy2 = max(0., min(float(image_size), x2)), max(0., min(float(image_size), y2))
    visible_area = max(0., cx2 - cx1) * max(0., cy2 - cy1)
    fraction = min(1., max(0., visible_area / ((x2 - x1) * (y2 - y1))))
    return (cx1, cy1, cx2, cy2), fraction, visible_area


def patch_overlap_weights(box_xyxy, image_size=336, patch_size=14):
    """Area intersection of box with patches, row-major [H/patch, W/patch]."""
    if image_size % patch_size:
        raise ValueError('Input size must be divisible by patch size')
    x1, y1, x2, y2 = box_xyxy
    n = image_size // patch_size
    coords = torch.arange(n, dtype=torch.float32) * patch_size
    overlap_x = (torch.minimum(coords + patch_size, torch.tensor(x2)) -
                 torch.maximum(coords, torch.tensor(x1))).clamp(min=0)
    overlap_y = (torch.minimum(coords + patch_size, torch.tensor(y2)) -
                 torch.maximum(coords, torch.tensor(y1))).clamp(min=0)
    return torch.outer(overlap_y, overlap_x).reshape(-1)


def pool_objects(dense: torch.Tensor, boxes: list, *, patch_size=14,
                 image_size=336, prefix_tokens=1):
    """Pool [L,T,D] dense features over boxes -> [O,L,D] in float32.

    Weights are geometric *patch overlap*; outputs are contextualized ViT
    representations, not isolated object appearance. Empty boxes are rejected.
    """
    if dense.ndim != 3:
        raise ValueError(f'Expected [L,T,D], got {tuple(dense.shape)}')
    n_patches = (image_size // patch_size) ** 2
    if dense.shape[1] != prefix_tokens + n_patches:
        raise ValueError('Unexpected token count')
    if not boxes:
        return torch.empty((0, dense.shape[0], dense.shape[2]), dtype=torch.float32)
    weights = torch.stack([patch_overlap_weights(b, image_size, patch_size) for b in boxes])
    sums = weights.sum(dim=1, keepdim=True)
    if (sums <= 0).any():
        raise ValueError('Box with zero visible area')
    weights = weights / sums
    patches = dense[:, prefix_tokens:, :].to(dtype=torch.float32)
    return torch.einsum('op,lpd->old', weights, patches).contiguous()
