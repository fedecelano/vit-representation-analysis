"""Run with: python scripts/test_region_pooling.py (no GPU required)."""
import torch
from representation_analysis.extraction.region_pooling import (
    patch_overlap_weights, pool_objects, transform_gqa_box)

g = {'original_width': 640, 'original_height': 480,
     'resized_width': 448, 'resized_height': 336,
     'crop_left': 56, 'crop_top': 0}
b, f, area = transform_gqa_box({'x': 80, 'y': 0, 'w': 100, 'h': 100}, g)
assert all(abs(a - v) < 1e-5 for a, v in zip(b, (0., 0., 70., 70.))) and abs(f - 1) < 1e-7
box = (0., 0., 21., 14.)
w = patch_overlap_weights(box)
assert torch.isclose(w.sum(), torch.tensor(294.))
assert torch.isclose(w[0], torch.tensor(196.))
assert torch.isclose(w[1], torch.tensor(98.))
# CLS value 999 must never affect pooled output.
dense = torch.zeros((14, 577, 2), dtype=torch.float16)
dense[:, 0, :] = 999
# Two intersected patches: 2/3 of first, 1/3 of second.
dense[:, 1, :] = 3
dense[:, 2, :] = 9
pooled = pool_objects(dense, [box])
assert pooled.shape == (1, 14, 2)
torch.testing.assert_close(pooled, torch.full_like(pooled, 5.))
# Tiny box inside a single patch is still valid.
tiny = pool_objects(dense, [(1., 1., 2., 2.)])
torch.testing.assert_close(tiny, torch.full_like(tiny, 3.))
print('Region pooling geometry tests passed')
