"""Interactive 3D view of a segmentation made by segment_3d.py.

Builds one surface mesh per cell, colored by its two-color class, and writes a
standalone HTML file you can open in any browser (rotate, zoom, hover a cell
to see its id, class and volume; click legend entries to hide a class).

    python view_3d.py results/1_cell_labels.tif results/1_cells.csv -o results/1_3d.html
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import tifffile
from scipy import ndimage as ndi
from skimage import measure

COLORS = {"only_a": "#d63cd6", "only_b": "#22c03a", "both": "#f2f2f2", "neither": "#7a7a7a"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", type=Path)
    ap.add_argument("cells", type=Path)
    ap.add_argument("-o", "--out", type=Path)
    ap.add_argument("--step", type=int, default=4, help="mesh coarseness in voxels (higher = lighter file)")
    p = ap.parse_args()

    with tifffile.TiffFile(p.labels) as tif:
        labels = tif.asarray()
        ij = tif.imagej_metadata or {}
        xres = tif.pages[0].tags["XResolution"].value
    dx = xres[1] / xres[0]
    spacing = (float(ij.get("spacing", dx)), dx, dx)
    df = pd.read_csv(p.cells).set_index("cell_id")
    class_codes = {1: "only_a", 2: "only_b", 3: "both", 4: "neither"}

    fig = go.Figure()
    shown = set()
    for cid, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None or cid not in df.index:
            continue
        # Pad the crop so every mesh is closed.
        sl = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in sl)
        mask = np.pad(labels[sl] == cid, 1)
        try:
            verts, faces, _, _ = measure.marching_cubes(mask.astype(np.float32), 0.5,
                                                        spacing=spacing, step_size=p.step)
        except (ValueError, RuntimeError):
            continue
        offset = np.array([(s.start - 1) * d for s, d in zip(sl, spacing)])
        z, y, x = np.round(verts + offset, 2).astype(np.float32).T
        row = df.loc[cid]
        key = class_codes[int(row.class_code)]
        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z, i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            color=COLORS[key], opacity=1.0 if key == "only_b" else 0.35,
            flatshading=True, name=row["class"], legendgroup=key, showlegend=key not in shown,
            hovertext=f"cell {cid}<br>{row['class']}<br>{row.volume_um3:.0f} µm³", hoverinfo="text",
            lighting=dict(ambient=0.5, diffuse=0.8, specular=0.2)))
        shown.add(key)

    fig.update_layout(
        title=f"{p.labels.stem.replace('_cell_labels', '')}: {len(df)} cells",
        scene=dict(aspectmode="data", xaxis_title="x (µm)", yaxis_title="y (µm)",
                   zaxis_title="z (µm)", bgcolor="#111"),
        paper_bgcolor="#111", font_color="#ddd", margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(itemsizing="constant"))
    out = p.out or p.labels.with_name(p.labels.stem.replace("_cell_labels", "") + "_3d.html")
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
