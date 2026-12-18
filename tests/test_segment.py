"""Offset removal and spot detection in segment_3d.py on small synthetic volumes."""

from types import SimpleNamespace

import numpy as np

import segment_3d as S


def test_offset_removed_only_when_present():
    rng = np.random.default_rng(0)
    img = (10000 + rng.poisson(0.5, (20, 30, 30))).astype(np.uint16)
    img[5:10, 5:10, 5:10] += 500
    out, offset = S.remove_offset(img)
    assert offset == 10000
    assert out.min() == 0 and out.max() > 490
    zero_based = rng.poisson(0.2, (10, 10, 10)).astype(np.uint8)
    same, offset = S.remove_offset(zero_based)
    assert offset == 0 and same is zero_based


def test_spots_found_and_assigned_to_their_cell():
    spacing = (0.25, 0.14, 0.14)
    shape = (40, 80, 80)
    z, y, x = np.indices(shape)
    img = np.full(shape, 20.0, np.float32) + np.random.default_rng(1).normal(0, 1, shape).astype(np.float32)
    centers = [(10, 20, 20), (20, 40, 50), (30, 60, 30)]
    for cz, cy, cx in centers:
        r2 = ((z - cz) * spacing[0]) ** 2 + ((y - cy) * spacing[1]) ** 2 + ((x - cx) * spacing[2]) ** 2
        img += 200 * np.exp(-r2 / (2 * 0.2 ** 2))
    cells = np.ones(shape, np.uint16)
    cells[:, :, 40:] = 2
    p = SimpleNamespace(spot_k=6.0, spot_min_voxels=4)
    spots = S.find_spots(img, cells, spacing, p)
    assert len(spots) == 3
    assert sorted(spots.cell_id) == [1, 1, 2]
