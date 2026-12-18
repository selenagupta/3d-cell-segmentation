"""Synthetic test cells with known geometry, for tests and benchmarks."""

import numpy as np


def doublet(radius=8.0, distance=8.0, spacing=(0.29, 0.21, 0.21), margin=2.0):
    """Label volume of two equal spheres pressed together, split by a flat face.

    Cell 1 is the sphere centered at x = -distance/2 cut at x = 0, cell 2 its
    mirror image. Returns (labels, origin) where origin is the (x, y, z)
    position in µm of the volume's first voxel, so physical coordinates are
    index * spacing + origin.
    """
    half = (radius + margin, radius + margin, radius + distance / 2 + margin)  # z, y, x
    axes = [np.arange(-h, h, s) for h, s in zip(half, spacing)]
    z, y, x = np.meshgrid(*axes, indexing="ij")
    labels = np.zeros(x.shape, np.uint16)
    r2 = y ** 2 + z ** 2
    labels[((x + distance / 2) ** 2 + r2 <= radius ** 2) & (x < 0)] = 1
    labels[((x - distance / 2) ** 2 + r2 <= radius ** 2) & (x >= 0)] = 2
    return labels, np.array([axes[2][0], axes[1][0], axes[0][0]])


def doublet_angles(radius, distance):
    """Exact angles (inside each cell, outside) at the rim of the contact face.

    At the rim, the free surface of each cell meets the flat face at
    arccos(-d / 2R) inside the cell; the outside angle is what is left of 360°.
    """
    inside = float(np.degrees(np.arccos(-distance / (2 * radius))))
    return inside, 360.0 - 2 * inside
