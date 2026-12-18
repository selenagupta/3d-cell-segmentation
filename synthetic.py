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


def tension_doublet(r1, r2, gamma_face, gamma_1=1.0, gamma_2=1.0, spacing=(0.29, 0.21, 0.21), margin=2.0):
    """Label volume of a cell pair in mechanical equilibrium, with known tensions.

    Each cell's free surface is part of a sphere (radius r1, r2) and the
    contact face is part of a third sphere through the same rim circle, like a
    double soap bubble but with tensions gamma_1, gamma_2 (free surfaces) and
    gamma_face. Pressures follow Young–Laplace (outside pressure 0):
    p_k = 2 gamma_k / r_k, and p_1 - p_2 = 2 gamma_face / r_face sets the face
    radius. The rim radius is then solved so the three tensions balance at the
    rim. Cell 1 is on the -x side and the rim lies in the plane x = 0.
    Returns (labels, truth) with truth a dict of the tensions, radii and
    pressures (pressures in units of tension per µm).
    """
    from itertools import product

    from scipy.optimize import brentq

    k_face = (gamma_1 / r1 - gamma_2 / r2) / gamma_face  # signed: > 0 bulges into cell 2
    if abs(k_face) < 1e-9:
        raise ValueError("equal pressures give a flat face; use doublet() instead")
    r_face = 1 / abs(k_face)

    def depth(r, a):  # distance from the rim plane to a sphere's center, over its radius
        return np.sqrt(max(r * r - a * a, 0.0)) / r

    # Force balance along the pair axis at the rim (balance across it is the
    # Laplace relation above). A cap bigger than a half sphere (s = 1) has its
    # center on its own side of the rim plane, a smaller one (s = -1) past it.
    for s1, s2 in product((1, -1), repeat=2):
        def balance(a):
            return gamma_1 * s1 * depth(r1, a) + gamma_2 * s2 * depth(r2, a) - gamma_face * depth(r_face, a)

        lo_a, hi_a = 1e-6, min(r1, r2, r_face) - 1e-9
        if balance(lo_a) * balance(hi_a) < 0:
            a = brentq(balance, lo_a, hi_a)
            break
    else:
        raise ValueError("no equilibrium shape for these tensions")
    x1 = -s1 * np.sqrt(r1 * r1 - a * a)  # sphere centers on the x axis
    x2 = s2 * np.sqrt(r2 * r2 - a * a)
    xf = -np.sign(k_face) * np.sqrt(r_face * r_face - a * a)

    half_yz = max(r1 if s1 > 0 else a, r2 if s2 > 0 else a) + margin
    xs = np.arange(x1 - r1 - margin, x2 + r2 + margin, spacing[2])
    ys = np.arange(-half_yz, half_yz, spacing[1])
    zs = np.arange(-half_yz, half_yz, spacing[0])
    z, y, x = np.meshgrid(zs, ys, xs, indexing="ij")
    rr = y ** 2 + z ** 2
    cap1 = ((x - x1) ** 2 + rr <= r1 * r1) & (x < 0)
    cap2 = ((x - x2) ** 2 + rr <= r2 * r2) & (x >= 0)
    # The lens between the rim plane and the face, on the side the face bulges into.
    lens = ((x - xf) ** 2 + rr <= r_face * r_face) & ((x >= 0) if k_face > 0 else (x < 0))
    labels = np.zeros(x.shape, np.uint16)
    if k_face > 0:
        labels[cap1 | lens] = 1
        labels[cap2 & ~lens] = 2
    else:
        labels[cap1 & ~lens] = 1
        labels[cap2 | lens] = 2
    truth = dict(gamma_face=gamma_face, gamma_1=gamma_1, gamma_2=gamma_2, r1=r1, r2=r2,
                 r_face=r_face, rim_radius=a, p1=2 * gamma_1 / r1, p2=2 * gamma_2 / r2,
                 dp_12=2 * gamma_1 / r1 - 2 * gamma_2 / r2)
    return labels, truth


def membrane_tissue(shape=(64, 256, 256), spacing=(0.29, 0.21, 0.21), cell_um=11.0, rng=None, faint=0.25,
                    filled=0.1, counts=(1.0, 8.0)):
    """A dense tissue imaged with a membrane stain, with its true cells: (image, labels).

    For training and testing segmentation where the answer is known. Cells
    are Voronoi cells of seeds at least 0.85 × `cell_um` apart, with faces
    bent by a smooth random warp, inside a tissue whose edge crosses the
    volume. Every face between two cells gets its own brightness; a share
    `faint` of faces is 3-10 times dimmer, as in deep or poorly stained parts
    of real stacks. Then, as in a microscope: haze inside cells (a share
    `filled` of cells is filled brightly, like a second stain), bright
    puncta, blur by an elongated point-spread function, loss of signal with
    depth, and photon noise at a random 1-8 photons per bright membrane voxel
    plus camera noise. Image values are in units of a typical membrane.
    """
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    from skimage.segmentation import find_boundaries

    rng = np.random.default_rng(rng)
    sp = np.asarray(spacing, float)
    ext = np.asarray(shape) * sp
    grid = np.stack(np.meshgrid(*[np.arange(n) * s for n, s in zip(shape, sp)], indexing="ij"), -1)

    # Tissue: inside a big random ellipsoid whose surface crosses the volume (x side).
    radii = ext * rng.uniform([1.5, 0.9, 0.9], [3.0, 1.4, 1.4]) + cell_um
    center = np.array([ext[0] / 2, ext[1] * rng.uniform(0.3, 0.7), ext[2] * rng.uniform(0.6, 0.9) - radii[2]])
    tissue = (((grid - center) / radii) ** 2).sum(-1) <= 1

    # Seeds by dart throwing, in a box padded by one cell so cells are cut by the volume's sides too.
    lo, hi = -cell_um, ext + cell_um
    pts = []
    for _ in range(20000):
        q = rng.uniform(lo, hi)
        if not pts or np.min(np.linalg.norm(np.asarray(pts) - q, axis=1)) >= 0.85 * cell_um:
            pts.append(q)
    pts = np.asarray(pts)
    # Smooth warp of space, so faces are curved, not flat.
    warp = np.stack([ndi.gaussian_filter(rng.normal(size=shape), 0.35 * cell_um / sp) for _ in range(3)], -1)
    warp *= 0.12 * cell_um / (warp.std() + 1e-9)
    _, nearest = cKDTree(pts).query((grid + warp).reshape(-1, 3))
    labels = (nearest.reshape(shape) + 1) * tissue
    ids = np.unique(labels[labels > 0])
    lut = np.zeros(labels.max() + 1, np.int64)
    lut[ids] = np.arange(1, len(ids) + 1)
    labels = lut[labels]
    n = len(ids)

    # Membranes: 2-voxel-thick sheets at every face, each face with its own brightness.
    sheet = find_boundaries(labels, mode="thick")
    hi_lab, lo_lab = ndi.maximum_filter(labels, size=3), ndi.minimum_filter(labels, size=3)
    face = rng.lognormal(0, 0.4, (n + 1) ** 2)
    dim = rng.random((n + 1) ** 2) < faint
    face[dim] *= rng.uniform(0.1, 0.33, dim.sum())
    outer = rng.uniform(0.8, 2.0, n + 1)
    key = lo_lab * (n + 1) + hi_lab
    bright = np.where(lo_lab == 0, outer[hi_lab], face[key])
    img = np.where(sheet, bright, 0.0)

    # Haze inside cells, some cells filled, a little haze outside the tissue, puncta.
    haze = rng.uniform(0.1, 0.5, n + 1)
    fill = rng.random(n + 1) < filled
    haze[fill] = rng.uniform(0.8, 2.0, fill.sum())
    haze[0] = rng.uniform(0.0, 0.08)
    texture = 1 + 0.3 * ndi.gaussian_filter(rng.normal(size=shape), 1.0 / sp) / 0.1
    img += haze[labels] * np.clip(texture, 0.3, None) * ~sheet
    n_dots = int(tissue.sum() * np.prod(sp) / 150)
    where = np.flatnonzero(tissue.ravel())
    if n_dots and len(where):
        img.ravel()[rng.choice(where, n_dots)] += rng.uniform(5, 20, n_dots)

    # Microscope: blur (elongated along z), depth loss, photon and camera noise.
    psf = np.array([rng.uniform(0.3, 0.5), rng.uniform(0.1, 0.15), rng.uniform(0.1, 0.15)])
    img = ndi.gaussian_filter(img, psf / sp)
    depth = np.arange(shape[0]) * sp[0]
    if rng.random() < 0.5:
        depth = depth[::-1]
    img *= np.exp(-depth / rng.uniform(20, 80))[:, None, None]
    c = rng.uniform(*counts)
    img = rng.poisson(np.clip(img, 0, None) * c) / c + rng.normal(0, rng.uniform(0, 0.1), shape)
    return img.astype(np.float32), labels.astype(np.uint16)
