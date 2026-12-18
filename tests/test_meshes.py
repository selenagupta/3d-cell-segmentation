"""Cell meshes: closed, outward-facing, true to the voxel volume and in x, y, z order."""

import numpy as np

from angles_3d import chain_segments
from mesh_3d import cell_meshes
from synthetic import doublet

SPACING = (0.29, 0.21, 0.21)


def test_meshes_are_closed_and_keep_volume():
    labels, _ = doublet(6, 6, SPACING)
    meshes = dict(cell_meshes(labels, SPACING))
    assert set(meshes) == {1, 2}
    for cid, mesh in meshes.items():
        voxel_volume = (labels == cid).sum() * np.prod(SPACING)
        assert mesh.is_watertight
        assert mesh.volume > 0  # normals point outward
        assert abs(mesh.volume / voxel_volume - 1) < 0.01


def test_mesh_axes_are_x_y_z():
    # A box long in x (the last array axis) must come out long in mesh x.
    labels = np.zeros((20, 20, 60), np.uint16)
    labels[5:15, 5:15, 5:55] = 1
    mesh = dict(cell_meshes(labels, (1.0, 1.0, 1.0), smooth_iter=0))[1]
    size = mesh.bounds[1] - mesh.bounds[0]
    assert size[0] > 4 * size[1] and size[0] > 4 * size[2]


def test_chain_segments_joins_a_square():
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    segs = np.stack([corners, np.roll(corners, -1, axis=0)], axis=1)[[2, 0, 3, 1]]  # shuffled
    loops = chain_segments(segs)
    assert len(loops) == 1 and len(loops[0]) == 4
