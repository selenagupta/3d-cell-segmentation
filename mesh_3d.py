"""Surface meshes of the cells segmented by segment_3d.py, for Blender and later analysis.

One closed triangle mesh per cell from marching cubes on its label, lightly
smoothed (Taubin, which keeps the volume) to remove the voxel staircase.
Coordinates are in µm with axes x, y, z, so the meshes import into Blender at
true scale and orientation.

    python mesh_3d.py results/1_cell_labels.tif results/1_cells.csv -o results/1_meshes

Writes `cell_<id>.stl` per cell, `cells.obj` with every cell as its own named
object (one Blender import), and `meshes.csv` with mesh size and a volume
check against the voxel count.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import trimesh
from scipy import ndimage as ndi
from skimage import measure


def read_labels(path):
    """Label volume (z, y, x) and voxel size (z, y, x) in µm from an ImageJ TIFF."""
    with tifffile.TiffFile(path) as tif:
        labels = tif.asarray()
        ij = tif.imagej_metadata or {}
        xres = tif.pages[0].tags["XResolution"].value
    dx = xres[1] / xres[0]
    return labels, (float(ij.get("spacing", dx)), dx, dx)


def cell_mesh(labels, cid, sl, spacing, step=1, smooth_iter=300):
    """Closed mesh of one label, vertices in µm as (x, y, z), or None if too small.

    `sl` is the label's bounding box from ndi.find_objects. The crop is padded
    by one voxel so the surface always closes.
    """
    sl = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in sl)
    mask = np.pad(labels[sl] == cid, 1)
    try:
        verts, faces, _, _ = measure.marching_cubes(mask.astype(np.float32), 0.5,
                                                    spacing=spacing, step_size=step)
    except (ValueError, RuntimeError):
        return None
    # The pad shifts the crop by one voxel; undo it and place the crop in the volume.
    offset = np.array([(s.start - 1) * d for s, d in zip(sl, spacing)])
    # (z, y, x) to (x, y, z). Swapping two axes mirrors the mesh, which turns
    # marching cubes' inward-facing triangles outward, so the winding stays.
    verts = (verts + offset)[:, ::-1]
    mesh = trimesh.Trimesh(verts, faces, process=True)
    if smooth_iter:
        trimesh.smoothing.filter_taubin(mesh, iterations=smooth_iter)
    return mesh


def cell_meshes(labels, spacing, ids=None, step=1, smooth_iter=300):
    """Yield (cell_id, mesh) for every label (or only `ids`)."""
    wanted = None if ids is None else set(int(i) for i in ids)
    for cid, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None or (wanted is not None and cid not in wanted):
            continue
        mesh = cell_mesh(labels, cid, sl, spacing, step, smooth_iter)
        if mesh is not None:
            yield cid, mesh


def object_name(cid, row):
    cls = str(row["class"]).replace(" ", "_") if row is not None else "cell"
    return f"cell_{cid:03d}_{cls}"


def write_obj(path, named_meshes):
    """One OBJ file with each mesh as its own `o` object (vertex indices are global)."""
    with open(path, "w") as f:
        f.write("# cells from mesh_3d.py, units: um\n")
        base = 1
        for name, mesh in named_meshes:
            f.write(f"o {name}\n")
            np.savetxt(f, mesh.vertices, fmt="v %.4f %.4f %.4f")
            np.savetxt(f, mesh.faces + base, fmt="f %d %d %d")
            base += len(mesh.vertices)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", type=Path, help="<name>_cell_labels.tif from segment_3d.py")
    ap.add_argument("cells", type=Path, nargs="?", help="<name>_cells.csv (adds the class to object names)")
    ap.add_argument("-o", "--out", type=Path, help="output folder (default: <name>_meshes next to the labels)")
    ap.add_argument("--step", type=int, default=1, help="marching-cubes step in voxels (higher = coarser)")
    ap.add_argument("--smooth", type=int, default=300,
                    help="Taubin smoothing iterations (0 = off); 300 gave the most accurate angles on test cells")
    ap.add_argument("--cells-only", type=int, nargs="+", metavar="ID", help="only mesh these cell ids")
    p = ap.parse_args()

    labels, spacing = read_labels(p.labels)
    df = pd.read_csv(p.cells).set_index("cell_id") if p.cells else None
    out = p.out or p.labels.with_name(p.labels.stem.replace("_cell_labels", "") + "_meshes")
    out.mkdir(parents=True, exist_ok=True)
    voxel_counts = np.bincount(labels.ravel())

    named, rows = [], []
    for cid, mesh in cell_meshes(labels, spacing, p.cells_only, p.step, p.smooth):
        row = df.loc[cid] if df is not None and cid in df.index else None
        name = object_name(cid, row)
        mesh.export(out / f"cell_{cid:03d}.stl")
        named.append((name, mesh))
        voxel_volume = voxel_counts[cid] * float(np.prod(spacing))
        rows.append(dict(cell_id=cid, name=name, vertices=len(mesh.vertices), faces=len(mesh.faces),
                         watertight=mesh.is_watertight, area_um2=round(mesh.area, 2),
                         mesh_volume_um3=round(mesh.volume, 2), voxel_volume_um3=round(voxel_volume, 2)))
    write_obj(out / "cells.obj", named)
    table = pd.DataFrame(rows)
    table.to_csv(out / "meshes.csv", index=False)
    err = (table.mesh_volume_um3 / table.voxel_volume_um3 - 1).abs()
    print(f"wrote {len(table)} meshes to {out} ({table.watertight.mean() * 100:.0f}% watertight, "
          f"mesh vs voxel volume within {err.median() * 100:.1f}% median, {err.max() * 100:.1f}% max)")


if __name__ == "__main__":
    main()
