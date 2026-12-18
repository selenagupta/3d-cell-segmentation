"""Contact angles and contact-face curvature of a cell pair, from 2D cross-sections.

For two touching cells, the cell meshes from mesh_3d.py are cut by two
perpendicular planes through the middle of their contact face, and everything
is measured on the 2D cell outlines in those planes:

- **Planes.** Both contain the contact-face normal (the axis from cell i to
  cell j), so they cross the rim of the contact face at right angles and the
  angles there are not skewed. The *thin* plane also contains the pair's
  thinnest direction, like a sagittal view of a flat doublet. The *wide* plane
  contains its widest direction, like a dorsal view.
- **Junction angles** (2 per plane). Where the contact face meets the outer
  surface, at both ends of the face. Three branches leave each junction: the
  contact face and the free outline of each cell. Each branch gets a
  quadratic fit and the angles are taken between their tangents at the junction:
  inside cell i, inside cell j, and outside (between the two free outlines).
- **Tip angles** (2 per plane). At each cell's far end (its outermost point
  along the pair axis), the angle between the outline's two sides there,
  measured inside the cell (180° for a rounded end), and the outline's
  curvature there (circle fit; negative for a dented end).
- **Contact-face curvature** (1 per plane). A circle fitted to the cell:cell
  boundary between the two junctions: radius, curvature (1/radius), the arc's
  central angle, and which cell it bulges into. Also the sagitta (how far the
  face bows off the straight line between its ends) and the circle's fit
  residual; a face that crosses that line by over 0.2 µm on both sides is
  reported as S-shaped instead of bulging into one cell.

    python angles_3d.py results/1_cell_labels.tif --pair 87 111
    python angles_3d.py results/double_pair_cell_labels.tif --pair 7 6 --image results/double_pair_overview.tif
    python angles_3d.py results/<name>_cell_labels.tif --pair 55+67 62   # 55+67: one cell split in two
    python angles_3d.py results/double_pair_cell_labels.tif --pair 4 3 --face-points face_4_3.csv

Writes `pair_<i>_<j>_angles.csv` (one row per plane), `pair_<i>_<j>_sections.png`
(both outlines with every measurement drawn on), the two cell meshes (STL) and
the cutting frame (`_frame.json`) for the matching 3D views in Blender.

If the segmentation put the cell:cell boundary in the wrong place, give
`--face-points`: points on the true boundary (e.g. traced by hand on two
cross-sections). The pair is re-split along a smooth surface through them
before measuring, and the whole label volume with this pair corrected is
written to `_labels.tif`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

# ---------------------------------------------------------------- 3D: planes


def pair_frame(labels, spacing, i, j):
    """Origin and axes (x, y, z, µm) for cutting the i / j pair.

    origin: center of the contact face. axis: contact-face normal, pointing
    from cell i to cell j. thin / wide: the pair's thinnest and widest
    directions perpendicular to the axis (principal axes of both cells).
    """
    sp = np.asarray(spacing)
    mi, mj = labels == i, labels == j
    # Contact face: midpoints between each i voxel and a j voxel next to it.
    face = []
    for ax in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[ax], b[ax] = slice(None, -1), slice(1, None)
        hit = (mi[tuple(a)] & mj[tuple(b)]) | (mj[tuple(a)] & mi[tuple(b)])
        zyx = np.argwhere(hit).astype(float)
        zyx[:, ax] += 0.5
        face.append(zyx)
    face = np.vstack(face)
    if len(face) < 10:
        raise ValueError(f"cells {i} and {j} do not touch")
    face_xyz = (face * sp)[:, ::-1]
    origin = face_xyz.mean(0)
    # Face normal: the face's direction of least spread, oriented i -> j.
    _, evecs = np.linalg.eigh(np.cov((face_xyz - origin).T))
    axis = evecs[:, 0]
    ci = (np.argwhere(mi) * sp)[:, ::-1].mean(0)
    cj = (np.argwhere(mj) * sp)[:, ::-1].mean(0)
    if axis @ (cj - ci) < 0:
        axis = -axis
    # Shape of the pair across the axis.
    both = (np.argwhere(mi | mj) * sp)[:, ::-1]
    rel = both - both.mean(0)
    rel -= np.outer(rel @ axis, axis)
    _, evecs = np.linalg.eigh(np.cov(rel.T))
    # evecs[:, 0] is (nearly) the axis itself, which has no spread left.
    wide, thin = evecs[:, 2], evecs[:, 1]
    return dict(origin=origin, axis=axis, wide=wide, thin=thin, centroid_i=ci, centroid_j=cj)


def section(mesh, origin, u, v):
    """Outline loops of a mesh in the plane through `origin` spanned by u, v.

    Returns a list of (n, 2) closed polylines in (u, v) coordinates, µm.
    """
    normal = np.cross(u, v)
    segs = trimesh.intersections.mesh_plane(mesh, normal, origin)
    if len(segs) == 0:
        return []
    rel = segs - origin
    return chain_segments(np.stack([rel @ u, rel @ v], axis=-1))


def chain_segments(segs, tol=1e-6):
    """Join unordered 2D segments (n, 2, 2) into polylines by shared endpoints."""
    pts = segs.reshape(-1, 2)
    keys = np.round(pts / tol).astype(np.int64)
    _, node = np.unique(keys, axis=0, return_inverse=True)
    node = node.reshape(-1, 2)
    coords = np.zeros((node.max() + 1, 2))
    coords[node.ravel()] = pts
    adj = {}
    for a, b in node:
        if a != b:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
    seen, lines = set(), []
    for start in adj:
        if start in seen:
            continue
        line, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [n for n in adj[cur] if n != prev and n not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            seen.add(cur)
            line.append(cur)
        if len(line) > 2:
            lines.append(coords[line])
    return lines


# ---------------------------------------------------------------- 2D: outlines


def resample(line, ds):
    """Closed polyline resampled at equal arc-length steps of about ds."""
    pts = np.vstack([line, line[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    n = max(int(s[-1] / ds), 8)
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])])


def largest_loop(lines):
    """The loop enclosing the largest area (a cut can also clip off small pieces)."""
    if not lines:
        return None
    areas = [abs(np.sum(x[:, 0] * np.roll(x[:, 1], -1) - np.roll(x[:, 0], -1) * x[:, 1])) / 2 for x in lines]
    return lines[int(np.argmax(areas))]


def fit_circle(q, max_radius=np.inf):
    """Geometric circle fit (least squares on distance to the circle).

    Returns (center, radius); (None, inf) if the points are nearly straight.
    Starts from the algebraic (Kasa) fit, which alone is biased towards small
    radii on short, noisy arcs such as a contact face that wiggles.
    """
    design = np.column_stack([q, np.ones(len(q))])
    (d, e, f), *_ = np.linalg.lstsq(design, -(q ** 2).sum(1), rcond=None)
    center = -np.array([d, e]) / 2
    r2 = center @ center - f
    if not 0 < r2 < max_radius ** 2:
        return None, np.inf

    def resid(c):
        return np.linalg.norm(q - c, axis=1) - np.linalg.norm(q - c, axis=1).mean()

    center = least_squares(resid, center, x_scale="jac").x
    radius = float(np.linalg.norm(q - center, axis=1).mean())
    if radius >= max_radius:
        return None, np.inf
    return center, radius


def arc_length(pts):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


def branch_tangent(pts, skip, reach):
    """Tangent where a branch starts, from a quadratic fitted to it.

    `pts` runs along the branch away from its start point pts[0]. Only points
    between `skip` and `reach` µm of arc length are fitted: the first bit is
    rounded off by the voxel grid and mesh smoothing, which would bias the
    tangent. In a local frame (x along the branch's mean direction), fit
    y = a + b x + c x² and take the slope at the start point. A quadratic
    handles straight and curved sides alike; a circle fit was less accurate on
    the synthetic tests (it overfits short, nearly straight sides).
    Returns (unit tangent pointing along the branch, local radius) or None.
    """
    s = arc_length(pts)
    q = pts[(s >= skip) & (s <= reach)]
    if len(q) < 5:
        return None
    rel = q - pts[0]
    chord = rel.mean(0) / np.linalg.norm(rel.mean(0))
    normal = np.array([-chord[1], chord[0]])
    _, b, c = np.polynomial.polynomial.polyfit(rel @ chord, rel @ normal, 2)
    t = chord + b * normal
    radius = (1 + b * b) ** 1.5 / abs(2 * c) if c else np.inf
    return t / np.linalg.norm(t), float(radius)


def angle_between(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def junction_sectors(t_face, t_i, t_j):
    """The three angles around a junction, which always add up to 360°.

    Inside cell i is the sector from the face tangent to outline i's tangent
    that does not contain outline j's tangent; likewise for cell j; the rest
    is outside. Unlike the plain angle between two tangents, a sector can
    exceed 180°, e.g. outside a junction that sits on a ridge of the outline.
    """
    f, ti, tj = (np.degrees(np.arctan2(t[1], t[0])) for t in (t_face, t_i, t_j))

    def ccw(a, b):
        return float((b - a) % 360.0)

    if ccw(f, ti) < ccw(f, tj):
        return ccw(f, ti), ccw(tj, f), ccw(ti, tj)
    return ccw(ti, f), ccw(f, tj), ccw(tj, ti)


def walk(loop, start, step, length, ds):
    """Points of a resampled loop from index `start` in direction `step`."""
    n = int(length / ds) + 2
    return loop[(start + step * np.arange(n)) % len(loop)]


def measure_section(li, lj, tol=0.1, ds=0.05, skip=0.5, reach=5.0):
    """All measurements in one plane, from outline i and outline j in (u, v) coordinates.

    u runs along the pair axis (cell i at negative u, cell j at positive u);
    v is the other in-plane direction. "Top" is the junction at larger v.
    """
    ci, cj = resample(li, ds), resample(lj, ds)
    tree_i, tree_j = cKDTree(ci), cKDTree(cj)
    shared = tree_j.query(ci)[0] < tol  # outline i points on the contact face
    n = len(ci)
    if shared.all() or not shared.any():
        raise ValueError("outlines do not share a contact face in this plane")

    # The contact face is the longest shared run of outline i; it ends in two junctions.
    runs = []
    for s0 in np.flatnonzero(shared & ~np.roll(shared, 1)):
        k = 0
        while shared[(s0 + k) % n] and k < n:
            k += 1
        runs.append((k, s0))
    length, s0 = max(runs)
    face_idx = (s0 + np.arange(length)) % n
    ends = [(face_idx[0], -1), (face_idx[-1], 1)]  # (index, direction that leaves the face)

    shared_j = tree_i.query(cj)[0] < tol
    look = np.arange(1, max(int(1.0 / ds), 2))
    junctions = []
    for k, step in ends:
        junction = ci[k]
        face = walk(ci, k, -step, reach, ds)
        free_i = walk(ci, k, step, reach, ds)
        # Outline j leaves the junction on whichever side it is not shared with i.
        kj = int(tree_j.query(junction)[1])
        counts = [shared_j[(kj + sgn * look) % len(cj)].sum() for sgn in (1, -1)]
        free_j = walk(cj, kj, 1 if counts[0] <= counts[1] else -1, reach, ds)
        fits = [branch_tangent(b, skip, reach) for b in (face, free_i, free_j)]
        if any(f is None for f in fits):
            raise ValueError("a junction branch is too short to fit")
        (t_face, _), (t_i, r_i), (t_j, r_j) = fits
        a_i, a_j, a_out = junction_sectors(t_face, t_i, t_j)
        junctions.append(dict(point=junction, angle_in_i=a_i, angle_in_j=a_j, angle_outside=a_out,
                              radius_free_i=r_i, radius_free_j=r_j,
                              tangents=(t_face, t_i, t_j)))
    junctions.sort(key=lambda d: -d["point"][1])  # top first

    # Tips: each cell's far end, its outermost point along the pair axis (as in
    # a side view with the pair lying horizontally); the angle there is between
    # the outline's two sides. The outline's curvature there comes from a circle
    # fitted to `reach` µm on either side: positive where the end is rounded
    # outwards (circle center inside the cell), negative where it is dented.
    tips = []
    for loop, sign in ((ci, -1), (cj, 1)):
        k = int(np.argmax(sign * loop[:, 0]))
        sides = [branch_tangent(walk(loop, k, s_, reach, ds), skip, reach) for s_ in (1, -1)]
        if any(f is None for f in sides):
            raise ValueError("a tip is too short to fit")
        near = np.vstack([walk(loop, k, -1, reach, ds)[::-1], walk(loop, k, 1, reach, ds)[1:]])
        center, radius = fit_circle(near, max_radius=1e4)
        curvature = 0.0 if center is None else float(np.sign(-sign * (center - loop[k])[0]) / radius)
        tips.append(dict(point=loop[k], angle=angle_between(sides[0][0], sides[1][0]),
                         tangents=(sides[0][0], sides[1][0]), radius_um=radius, curvature_per_um=curvature))

    # Contact-face curvature, from the face points away from both junctions.
    face_pts = ci[face_idx]
    s = arc_length(face_pts)
    inner = face_pts[(s >= skip) & (s <= s[-1] - skip)]
    chord = float(np.linalg.norm(face_pts[-1] - face_pts[0]))
    center, radius = fit_circle(inner, max_radius=1e4)
    if center is None or chord / (2 * radius) < np.sin(np.radians(1.0)):  # arc under 2°: flat
        radius = np.inf if center is None else radius
        curvature = 0.0 if center is None else 1.0 / radius
        arc_deg = 0.0 if center is None else float(np.degrees(2 * np.arcsin(chord / (2 * radius))))
        bulge = "flat"
    else:
        curvature = 1.0 / radius
        arc_deg = float(np.degrees(2 * np.arcsin(min(chord / (2 * radius), 1.0))))
        # An arc bulges away from its circle's center: into j if the center is on i's side.
        mid = face_pts[len(face_pts) // 2]
        bulge = "into j" if (center - mid)[0] < 0 else "into i"
    # Model-free checks: how far the face bows off its chord (sagitta) and
    # how well the circle fits. A face that crosses its chord by more than
    # 0.2 µm on both sides is S-shaped; one circle does not describe it.
    along = (face_pts[-1] - face_pts[0]) / max(chord, 1e-9)
    off = (face_pts - face_pts[0]) @ np.array([-along[1], along[0]])
    sagitta = float(np.abs(off).max())
    if center is not None:
        rms = float(np.sqrt(np.mean((np.linalg.norm(inner - center, axis=1) - radius) ** 2)))
    else:
        rms = float(np.sqrt(np.mean(((inner - face_pts[0]) @ np.array([-along[1], along[0]])) ** 2)))
    if off.max() > 0.2 and off.min() < -0.2:
        bulge = "S-shaped"
    face = dict(points=face_pts, chord_um=chord, radius_um=radius, curvature_per_um=curvature,
                arc_deg=arc_deg, bulge=bulge, center=center, sagitta_um=sagitta, fit_rms_um=rms)
    return dict(junctions=junctions, tips=tips, face=face, outline_i=ci, outline_j=cj)


# ---------------------------------------------------------------- pair


def measure_pair(labels, spacing, mesh_i, mesh_j, i, j, **kw):
    """Measurements in the thin and wide planes. Returns (frame, {plane: result})."""
    fr = pair_frame(labels, spacing, i, j)
    out = {}
    for name in ("thin", "wide"):
        u, v = fr["axis"], fr[name]
        li = largest_loop(section(mesh_i, fr["origin"], u, v))
        lj = largest_loop(section(mesh_j, fr["origin"], u, v))
        if li is None or lj is None:
            raise ValueError(f"the {name} plane misses a cell")
        out[name] = measure_section(li, lj, **kw)
    return fr, out


def table(i, j, results):
    rows = []
    for name, r in results.items():
        row = dict(cell_i=i, cell_j=j, plane=name)
        for pos, jn in zip(("top", "bottom"), r["junctions"]):
            for key in ("angle_in_i", "angle_in_j", "angle_outside",
                        "radius_free_i", "radius_free_j"):
                row[f"{pos}_{key}"] = round(jn[key], 2)
        row["tip_i_angle"] = round(r["tips"][0]["angle"], 2)
        row["tip_j_angle"] = round(r["tips"][1]["angle"], 2)
        row["tip_i_radius_um"] = round(r["tips"][0]["radius_um"], 2)
        row["tip_j_radius_um"] = round(r["tips"][1]["radius_um"], 2)
        row["tip_i_curvature_per_um"] = round(r["tips"][0]["curvature_per_um"], 4)
        row["tip_j_curvature_per_um"] = round(r["tips"][1]["curvature_per_um"], 4)
        f = r["face"]
        row.update(face_chord_um=round(f["chord_um"], 2), face_radius_um=round(f["radius_um"], 2),
                   face_curvature_per_um=round(f["curvature_per_um"], 4), face_arc_deg=round(f["arc_deg"], 2),
                   face_sagitta_um=round(f["sagitta_um"], 3), face_fit_rms_um=round(f["fit_rms_um"], 3),
                   face_bulge=f["bulge"])
        rows.append(row)
    return pd.DataFrame(rows)


def section_labels(result, px=0.05, pad=1.0):
    """One plane's two cell outlines drawn as a 2D label image (cell i = 1, cell j = 2).

    Columns run along u (cell i on the left), rows down v (the top junction is
    near the top), at `px` µm per pixel: the input for fiji/pair_angles.ijm.
    """
    from skimage.draw import polygon

    li, lj = result["outline_i"], result["outline_j"]
    pts = np.vstack([li, lj])
    (u0, v0), (u1, v1) = pts.min(0) - pad, pts.max(0) + pad
    img = np.zeros((int(np.ceil((v1 - v0) / px)), int(np.ceil((u1 - u0) / px))), np.uint8)
    for k, loop in ((1, li), (2, lj)):
        rr, cc = polygon((v1 - loop[:, 1]) / px, (loop[:, 0] - u0) / px, img.shape)
        img[rr, cc] = k
    return img


def plane_image(volume, spacing, frame, plane, half=30.0, step=0.1):
    """The image volume (z, y, x) resampled in one cutting plane, in the plot's (u, v) µm."""
    from scipy import ndimage as ndi

    o, u, v = (np.asarray(frame[k]) for k in ("origin", "axis", plane))
    grid = np.arange(-half, half + step / 2, step)
    U, V = np.meshgrid(grid, grid)
    xyz = o + U[..., None] * u + V[..., None] * v
    idx = [xyz[..., 2] / spacing[0], xyz[..., 1] / spacing[1], xyz[..., 0] / spacing[2]]
    img = ndi.map_coordinates(volume.astype(np.float32), idx, order=1, cval=np.nan)
    return img, (-half, half, -half, half)


def plot(results, i, j, path, ray=3.0, images=None):
    """Outlines, tangents and angles per plane; `images` = {plane: (2D image, extent)} underneath."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(results), figsize=(6.5 * len(results), 5.5), facecolor="black")
    for ax, (name, r) in zip(np.atleast_1d(axes), results.items()):
        ax.set_facecolor("black")
        if images and name in images:
            img, extent = images[name]
            ok = np.isfinite(img)
            lo, hi = np.percentile(img[ok], [1, 99.7]) if ok.any() else (0, 1)
            ax.imshow(np.where(ok, img, lo), extent=extent, origin="lower", cmap="gray",
                      vmin=lo, vmax=hi, interpolation="bilinear")
        for loop in (r["outline_i"], r["outline_j"]):
            closed = np.vstack([loop, loop[:1]])
            ax.plot(closed[:, 0], closed[:, 1], color="#3cdc50", lw=1.2)
        f = r["face"]
        ax.plot(f["points"][:, 0], f["points"][:, 1], color="#ffd23c", lw=2)
        for jn in r["junctions"]:
            p = jn["point"]
            for t in jn["tangents"]:
                ax.plot([p[0], p[0] + ray * t[0]], [p[1], p[1] + ray * t[1]], color="white", lw=0.8)
            ax.add_patch(plt.Circle(p, 1.2, fill=False, color="#ff3c3c", lw=1.5))
            # The angle inside each cell, written on that cell's side of the junction.
            dy = 12 if p[1] > 0 else -12
            for key, dx in (("angle_in_i", -16), ("angle_in_j", 16)):
                ax.annotate(f"{jn[key]:.0f}°", p, (dx, dy), textcoords="offset points", color="white",
                            fontsize=9, ha="right" if dx < 0 else "left", va="center")
        for tip, dx in zip(r["tips"], (-1, 1)):
            p = tip["point"]
            for t in tip["tangents"]:
                ax.plot([p[0], p[0] + ray * t[0]], [p[1], p[1] + ray * t[1]], color="white", lw=0.8)
            ax.add_patch(plt.Circle(p, 1.2, fill=False, color="#ff3c3c", lw=1.5))
            ax.annotate(f"{tip['angle']:.0f}°", p, (dx * 22, 0), textcoords="offset points", color="white",
                        fontsize=8, ha="center", va="center")
        into = {"into i": f"into {i}", "into j": f"into {j}"}.get(f["bulge"], f["bulge"])
        if f["bulge"] == "flat":
            desc = "flat"
        elif f["bulge"] == "S-shaped":
            desc = f"S-shaped (bows up to {f['sagitta_um']:.1f} µm off straight)"
        else:
            desc = f"R = {f['radius_um']:.1f} µm, arc {f['arc_deg']:.0f}°, bulges {into}"
        ax.set_title(f"{name} plane: cell {i} (left) | cell {j} (right)\ncontact face {desc}",
                     color="white", fontsize=10)
        ax.set_aspect("equal")
        pts = np.vstack([r["outline_i"], r["outline_j"]])
        lo, hi = pts.min(0) - 3, pts.max(0) + 3
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.tick_params(colors="gray")
        ax.set_xlabel("µm along pair axis", color="gray")
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor="black")
    plt.close(fig)


def split_along_points(pair, spacing, points_xyz, ridge=1.0, edge=1.0):
    """Re-split a pair along a smooth surface through hand-placed boundary points.

    For when the segmentation put the cell:cell boundary in the wrong place.
    `points_xyz` (µm, x y z) lie on the true boundary, e.g. traced on two
    cross-sections. Points closer than `edge` µm to the pair's outer surface
    are dropped (a traced line often runs on along the outline). In the
    current pair frame the boundary is fitted as
    u = a + b t + c w + d t² + e w² + f t w (u along the pair axis, t and w
    the thin and wide directions); a small ridge penalty keeps the quadratic
    terms the points do not pin down (e.g. t w for two planes) near zero.
    Voxels of both cells on the cell-i side of that surface become cell i;
    stray bits cut off from the main body of a cell go to the other cell.
    Returns the new pair volume (1 / 2) and the RMS distance along u of the
    points from the fitted surface.
    """
    sp = np.asarray(spacing)
    fr = pair_frame(pair, spacing, 1, 2)
    union = pair > 0
    sl = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in ndi.find_objects(union.astype(np.uint8))[0])
    u_crop = union[sl]
    depth = ndi.distance_transform_edt(u_crop, sampling=sp)
    pts = np.asarray(points_xyz, float)
    idx = np.round(pts[:, ::-1] / sp - [s.start for s in sl]).astype(int)
    ok = np.all((idx >= 0) & (idx < u_crop.shape), axis=1)
    ok[ok] = depth[tuple(idx[ok].T)] >= edge
    if ok.sum() < 10:
        raise ValueError("fewer than 10 boundary points lie inside the pair")
    rel = pts[ok] - fr["origin"]
    u, t, w = rel @ fr["axis"], rel @ fr["thin"], rel @ fr["wide"]

    def design(t, w):
        return np.column_stack([np.ones_like(t), t, w, t * t, w * w, t * w])

    X = design(t, w)
    penalty = np.diag([0, 0, 0, 1, 1, 1]) * ridge * len(u) * 1e-3
    coef = np.linalg.solve(X.T @ X + penalty, X.T @ u)
    rms = float(np.sqrt(np.mean((u - X @ coef) ** 2)))

    zyx = np.argwhere(u_crop)
    vox = ((zyx + [s.start for s in sl]) * sp)[:, ::-1] - fr["origin"]
    gap = vox @ fr["axis"] - design(vox @ fr["thin"], vox @ fr["wide"]) @ coef
    crop = np.zeros(u_crop.shape, pair.dtype)
    crop[tuple(zyx.T)] = np.where(gap < 0, 1, 2)
    for k in (1, 2):
        parts, n = ndi.label(crop == k)
        if n > 1:
            main = np.argmax(np.bincount(parts.ravel())[1:]) + 1
            crop[(parts > 0) & (parts != main)] = 3 - k
    out = np.zeros_like(pair)
    out[sl] = crop
    return out, rms


def read_points(path):
    """x_um, y_um, z_um columns from a CSV file."""
    df = pd.read_csv(path)
    return df[["x_um", "y_um", "z_um"]].to_numpy(float)


def pair_volume(labels, group_i, group_j):
    """Label volume holding only the pair: 1 = cells in group_i, 2 = cells in group_j.

    A group of several ids merges cells that the segmentation split apart.
    """
    pair = np.zeros(labels.shape, np.uint8)
    pair[np.isin(labels, group_i)] = 1
    pair[np.isin(labels, group_j)] = 2
    return pair


def parse_group(text):
    return [int(x) for x in text.replace("+", ",").split(",") if x]


def main():
    from mesh_3d import cell_meshes, read_labels

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", type=Path, help="<name>_cell_labels.tif from segment_3d.py")
    ap.add_argument("--pair", nargs=2, required=True, metavar=("I", "J"),
                    help="the two touching cells; join ids with + to merge cells split by the "
                         "segmentation (e.g. 55+67 62)")
    ap.add_argument("--smooth", type=int, default=300, help="Taubin smoothing iterations for the meshes")
    ap.add_argument("--skip", type=float, default=0.5, help="outline length ignored next to each corner, µm")
    ap.add_argument("--reach", type=float, default=5.0, help="outline length fitted at each corner, µm")
    ap.add_argument("--face-points", type=Path,
                    help="CSV of points (x_um, y_um, z_um) on the true cell:cell boundary: re-split the "
                         "pair along a smooth surface through them before measuring")
    ap.add_argument("--image", type=Path,
                    help="ImageJ TIFF to draw under the outlines, e.g. <name>_overview.tif from segment_3d.py")
    ap.add_argument("--channel", type=int, default=0, help="channel of --image to draw (default: 0)")
    ap.add_argument("--section-tifs", action="store_true",
                    help="also write each plane's outlines as a 2D label image, for fiji/pair_angles.ijm")
    ap.add_argument("-o", "--out", type=Path, help="output folder (default: next to the labels)")
    p = ap.parse_args()

    names = [x.replace(",", "+") for x in p.pair]
    labels, spacing = read_labels(p.labels)
    pair = pair_volume(labels, parse_group(p.pair[0]), parse_group(p.pair[1]))
    if p.face_points:
        pair, rms = split_along_points(pair, spacing, read_points(p.face_points))
        moved = int((pair != pair_volume(labels, parse_group(p.pair[0]), parse_group(p.pair[1]))).sum())
        print(f"re-split along {p.face_points.name}: points within {rms:.2f} µm (RMS) of the surface, "
              f"{moved * np.prod(spacing):.0f} µm³ changed cell")
    meshes = dict(cell_meshes(pair, spacing, smooth_iter=p.smooth))
    if set(meshes) != {1, 2}:
        raise SystemExit(f"cell ids not found in {p.labels.name}: {p.pair}")
    frame, results = measure_pair(pair, spacing, meshes[1], meshes[2], 1, 2, skip=p.skip, reach=p.reach)

    out = p.out or p.labels.parent
    out.mkdir(parents=True, exist_ok=True)
    stem = f"pair_{names[0]}_{names[1]}"
    for k, name in zip((1, 2), names):
        meshes[k].export(out / f"{stem}_cell_{name}.stl")
    # The cutting frame, so blender/render_cells.py can render the matching 3D views.
    (out / f"{stem}_frame.json").write_text(json.dumps(
        {k: np.round(v, 5).tolist() for k, v in frame.items()}, indent=1))
    df = table(*names, results)
    df.to_csv(out / f"{stem}_angles.csv", index=False)
    if p.face_points:
        import tifffile

        # The whole label volume with this pair re-split, so meshes, renders and
        # per-cell counts (segment_3d.py --labels) can be redone from it.
        ids = [parse_group(x)[0] for x in p.pair]
        relabeled = labels.copy()
        both = pair > 0
        relabeled[both] = np.where(pair[both] == 1, ids[0], ids[1])
        tifffile.imwrite(out / f"{stem}_labels.tif", relabeled, imagej=True, compression="zlib",
                         resolution=(1 / spacing[2], 1 / spacing[1]),
                         metadata=dict(spacing=spacing[0], unit="um", axes="ZYX"))
    if p.section_tifs:
        import tifffile

        for name, r in results.items():
            tifffile.imwrite(out / f"{stem}_{name}_section.tif", section_labels(r), imagej=True,
                             resolution=(1 / 0.05, 1 / 0.05), metadata=dict(unit="um"))
    images = None
    if p.image:
        import tifffile

        vol = tifffile.imread(p.image)
        if vol.ndim == 4:  # Z, C, Y, X
            vol = vol[:, p.channel]
        images = {k: plane_image(vol, spacing, frame, k) for k in results}
    plot(results, *names, out / f"{stem}_sections.png", images=images)
    cols = ["plane", "top_angle_in_i", "top_angle_in_j", "bottom_angle_in_i", "bottom_angle_in_j",
            "tip_i_angle", "tip_j_angle",
            "face_radius_um", "face_arc_deg", "face_sagitta_um", "face_bulge"]
    print(df[cols].to_string(index=False))
    extra = (", _labels.tif" if p.face_points else "") + (", _thin_section.tif, _wide_section.tif"
                                                          if p.section_tifs else "")
    print(f"-> {out / stem}_angles.csv, _sections.png, _frame.json, _cell_*.stl{extra}")


if __name__ == "__main__":
    main()
