"""3D two-color cell segmentation of a Zeiss CZI z-stack.

Pipeline
--------
1. Load the two fluorescence channels (for raw Airyscan files the "AiryScan Sum"
   channels are used automatically) plus voxel size from the CZI metadata.
2. Merge both membrane channels into one image (after matching their
   brightness), so cells labelled by either color are found.
3. Find the tissue outline, place one seed per cell at the minima of the
   smoothed membrane signal, and grow cells with a 3D watershed. Thin
   sheet-like labels along the surface (not real cells) are dropped.
4. Score every cell by how much of its own membrane is positive in each
   channel and give it a color code: 1 = channel A only, 2 = channel B only,
   3 = both, 4 = neither.
5. Also segment each channel on its own into 3D objects (connected regions).
6. Write label volumes (TIFF), per-cell and per-object tables (CSV), a
   two-color overlay figure (PNG), and a multichannel ImageJ TIFF for Fiji/napari.

Usage
-----
    python segment_3d.py path/to/file.czi -o results/
    python segment_3d.py file.czi --channels magenta green --seed-h 0.15

Run `python segment_3d.py -h` for all tuning parameters.
"""

import argparse
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import czifile
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from skimage import filters, measure, morphology, segmentation

CLASS_NAMES = {1: "A only", 2: "B only", 3: "both", 4: "neither"}


# --------------------------------------------------------------------------- I/O


def read_czi(path):
    """Return {color_name: zyx array}, voxel size (z, y, x) in µm, channel info."""
    with czifile.CziFile(path) as czi:
        root = ET.fromstring(czi.metadata())

        voxel = {}
        for d in root.iter("Distance"):
            if d.get("Id") in "XYZ" and d.findtext("Value"):
                voxel[d.get("Id")] = float(d.findtext("Value")) * 1e6
        spacing = (voxel.get("Z", 1.0), voxel.get("Y", 1.0), voxel.get("X", 1.0))

        display = root.find(".//DisplaySetting/Channels")
        channels = []
        for i, ch in enumerate(display if display is not None else []):
            channels.append(
                dict(
                    index=i,
                    name=ch.get("Name"),
                    type=(ch.findtext(".//ChannelType") or "").strip(),
                    color=(ch.findtext("Color") or "").strip().upper(),
                )
            )

        # Raw Airyscan: C holds the 32-element raw data plus "AiryScanSum"
        # channels; the sum channels are the confocal-equivalent images.
        sums = [c for c in channels if c["type"] == "AiryScanSum"]
        use = sums if sums else [c for c in channels if "Raw" not in c["type"]]
        if not use:
            use = channels
        for c in use:
            c["label"] = color_label(c["color"]) or f"ch{c['index']}"

        entries = list(czi.filtered_subblock_directory)
        dims0 = dict(zip(entries[0].dims, entries[0].shape))
        nz = 1 + max(dict(zip(e.dims, e.start)).get("Z", 0) for e in entries)
        ny, nx = dims0["Y"], dims0["X"]
        wanted = {c["index"]: c["label"] for c in use}
        out = {lab: np.zeros((nz, ny, nx), entries[0].dtype) for lab in wanted.values()}
        for e in entries:
            st = dict(zip(e.dims, e.start))
            if st.get("C", 0) not in wanted or st.get("H", 0) or st.get("T", 0):
                continue
            img = e.asimage(czi).asarray().reshape(ny, nx)
            out[wanted[st.get("C", 0)]][st.get("Z", 0)] = img
    return out, spacing, use


def color_label(hex_color):
    """Map a ZEN display color (#AARRGGBB or #RRGGBB) to a simple name."""
    h = hex_color.lstrip("#")[-6:]
    if len(h) != 6:
        return None
    r, g, b = (int(h[i : i + 2], 16) > 128 for i in (0, 2, 4))
    return {
        (False, True, False): "green",
        (True, False, True): "magenta",
        (True, False, False): "red",
        (False, False, True): "blue",
        (True, True, False): "yellow",
        (False, True, True): "cyan",
    }.get((r, g, b))


# ------------------------------------------------------------------ processing


def sigma_vox(sigma_um, spacing):
    return tuple(sigma_um / s for s in spacing)


def smooth(img, spacing, sigma_um):
    return filters.gaussian(img.astype(np.float32), sigma_vox(sigma_um, spacing), preserve_range=True)


def foreground_level(sm):
    """Mean intensity of the voxels above Otsu: a robust 'how bright is signal'."""
    return float(sm[sm > filters.threshold_otsu(sm)].mean())


def segment_cells(img, spacing, p):
    """Seeded 3D watershed of cells from a membrane image."""
    t = time.time()
    norm = membrane_contrast(img, spacing, p)

    # Tissue mask and seeds are found on an XY-binned copy (faster, and closer
    # to isotropic voxels); the final watershed runs at full resolution.
    b = p.bin
    small = bin_xy(img, b)
    sspacing = (spacing[0], spacing[1] * b, spacing[2] * b)

    # Tissue: membrane signal above threshold, gaps closed with a ball of
    # radius --tissue-close, then holes (dark cell interiors) filled.
    s6 = smooth(small, sspacing, 0.6)
    thr = p.tissue_threshold or filters.threshold_otsu(s6) * p.tissue_factor
    tissue = morphology.remove_small_objects(s6 > thr, max_size=200)
    pad = int(np.ceil(p.tissue_close / min(sspacing))) + 1
    tissue = ndi.binary_closing(np.pad(tissue, pad), structure=ellipsoid(p.tissue_close, sspacing))
    tissue = tissue[pad:-pad, pad:-pad, pad:-pad]
    tissue = ndi.binary_fill_holes(tissue)
    for z in range(tissue.shape[0]):
        tissue[z] = ndi.binary_fill_holes(tissue[z])
    tissue = keep_largest(tissue)
    print(f"  tissue threshold {thr:.2f}: {tissue.mean() * 100:.1f}% of volume ({time.time() - t:.0f}s)")

    # Seeds: one regional minimum of the smoothed membrane signal per cell,
    # ignoring the hazy rim just inside the tissue edge.
    snorm = membrane_contrast(small, sspacing, p)
    basins = smooth(snorm, sspacing, p.seed_smooth)
    edge_dist = ndi.distance_transform_edt(tissue, sampling=sspacing)
    markers, nseeds = ndi.label(morphology.h_minima(basins, p.seed_h) & (edge_dist >= p.edge_margin))
    print(f"  seeds: {nseeds} ({time.time() - t:.0f}s)")

    # Flood from the cell seeds and from a background seed (a shell just
    # outside the tissue) at once over the full-resolution membrane signal,
    # so the background claims the out-of-focus haze up to the outermost
    # membrane. The background may only take the outer --rim of the tissue;
    # anything deeper it reached through a gap goes back to the cells.
    rim = unbin_xy(edge_dist < p.rim, b, img.shape)
    outer = ndi.binary_dilation(tissue, iterations=max(1, int(round(1.0 / sspacing[1]))))
    region = unbin_xy(outer, b, img.shape)
    tissue = unbin_xy(tissue, b, img.shape)
    markers = (unbin_xy(markers, b, img.shape) * tissue).astype(np.int32)
    bg = nseeds + 1
    markers[region & ~tissue] = bg
    labels = segmentation.watershed(norm, markers, mask=region)
    background = (labels == bg) & (rim | ~tissue)
    labels[labels == bg] = 0
    labels = segmentation.watershed(norm, labels, mask=tissue & ~background)
    tissue &= ~background

    # Drop specks and thin sheets (e.g. the gap between the outer membrane
    # and the tissue edge): a real cell has a thick interior somewhere.
    min_vox = int(p.min_volume / np.prod(spacing))
    labels = morphology.remove_small_objects(labels, max_size=min_vox - 1)
    inside = (labels > 0) & ~segmentation.find_boundaries(labels, mode="inner")
    depth = ndi.distance_transform_edt(inside, sampling=spacing)
    ids = np.arange(1, labels.max() + 1)
    radius = np.zeros(labels.max() + 1)
    radius[ids] = ndi.maximum(depth, labels, ids)
    thin = radius < p.min_radius
    thin[0] = False
    labels[thin[labels]] = 0
    labels, _, _ = segmentation.relabel_sequential(labels)
    print(f"  cells: {labels.max()} (dropped {int(thin[ids].sum() - (radius[ids] == 0).sum())} thin) "
          f"({time.time() - t:.0f}s)")
    return labels.astype(np.uint16), tissue


def membrane_contrast(img, spacing, p):
    """Smoothed signal divided by its local mean, which evens out depth loss."""
    sm = smooth(img, spacing, p.smooth)
    local = filters.gaussian(sm, sigma_vox(p.local_window, spacing), preserve_range=True)
    return (sm / (local + p.noise_floor)).astype(np.float32)


def bin_xy(img, b):
    if b == 1:
        return img
    z, y, x = img.shape
    img = img[:, : y // b * b, : x // b * b]
    return img.reshape(z, y // b, b, x // b, b).mean((2, 4))


def unbin_xy(arr, b, shape):
    if b == 1:
        return arr
    up = arr.repeat(b, 1).repeat(b, 2)
    out = np.zeros(shape, arr.dtype)
    out[:, : up.shape[1], : up.shape[2]] = up[:, : shape[1], : shape[2]]
    return out


def ellipsoid(radius_um, spacing):
    g = np.ogrid[tuple(slice(-int(radius_um / s), int(radius_um / s) + 1) for s in spacing)]
    return sum((gi * s / radius_um) ** 2 for gi, s in zip(g, spacing)) <= 1


def channel_mask(sm, tissue, spacing, p, threshold=None):
    """Threshold one smoothed channel into a 3D mask and connected objects."""
    thr = threshold or filters.threshold_otsu(sm[tissue] if tissue.any() else sm)
    mask = sm > thr
    mask = morphology.remove_small_objects(mask, max_size=int(p.min_object / np.prod(spacing)) - 1)
    objects = measure.label(mask)
    return mask, objects.astype(np.uint16 if objects.max() < 65536 else np.uint32), thr


def labelled_membrane(sm, tissue, spacing, p):
    """Voxels brighter than their surroundings and than background noise.

    Unlike a single global threshold this still finds dim membranes deep in
    the sample, so classification does not fade with depth.
    """
    local = filters.gaussian(sm, sigma_vox(p.local_window, spacing), preserve_range=True)
    outside = sm[~ndi.binary_dilation(tissue, iterations=10)]
    noise = outside.mean() + 4 * outside.std() if outside.size else 0
    return (sm / (local + p.noise_floor) > p.contrast) & (sm > noise)


def score_cells(labels, chans, masks, keys, spacing, p):
    """Per-cell measurements; each channel is scored on the cell's own membrane."""
    vox = float(np.prod(spacing))
    boundary = segmentation.find_boundaries(labels, mode="inner")
    shell = ndi.binary_dilation(boundary, iterations=2) & (labels > 0)

    idx = np.arange(1, labels.max() + 1)
    ones = np.ones_like(labels, np.uint8)
    shell_n = np.maximum(ndi.sum_labels(shell, labels, idx), 1)
    cz, cy, cx = np.array(ndi.center_of_mass(ones, labels, idx)).T
    df = pd.DataFrame(
        dict(
            cell_id=idx,
            volume_um3=(ndi.sum_labels(ones, labels, idx) * vox).round(2),
            centroid_z_um=(cz * spacing[0]).round(2),
            centroid_y_um=(cy * spacing[1]).round(2),
            centroid_x_um=(cx * spacing[2]).round(2),
        )
    )
    for k, frac in zip(keys, p.positive_fraction):
        df[f"{k}_membrane_mean"] = (ndi.sum_labels(chans[k] * shell, labels, idx) / shell_n).round(3)
        df[f"{k}_membrane_fraction"] = (ndi.sum_labels(masks[k] & shell, labels, idx) / shell_n).round(3)
        df[f"{k}_positive"] = df[f"{k}_membrane_fraction"] >= frac
    a, b = (df[f"{k}_positive"] for k in keys)
    df["class_code"] = np.select([a & ~b, ~a & b, a & b], [1, 2, 3], 4)
    df["class"] = df.class_code.map(
        {1: f"{keys[0]} only", 2: f"{keys[1]} only", 3: "both", 4: "neither"})
    return df


def keep_largest(mask):
    lab, n = ndi.label(mask)
    if n <= 1:
        return mask
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == sizes.argmax()


# --------------------------------------------------------------------- outputs


def save_outputs(out, name, chans, spacing, labels, objects, df, keys):
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(spacing=spacing[0], unit="um", axes="ZYX")
    res = (1 / spacing[2], 1 / spacing[1])
    tifffile.imwrite(out / f"{name}_cell_labels.tif", labels, imagej=True, resolution=res, metadata=meta)

    # Cell labels recoloured by class code (1 A only, 2 B only, 3 both, 4 neither).
    lut = np.zeros(labels.max() + 1, np.uint8)
    lut[df.cell_id] = df.class_code
    classes = lut[labels]
    tifffile.imwrite(out / f"{name}_cell_classes.tif", classes, imagej=True, resolution=res, metadata=meta)

    for k in keys:
        tifffile.imwrite(out / f"{name}_{k}_objects.tif", objects[k], imagej=True,
                         resolution=res, metadata=meta)
        rows = []
        for r in measure.regionprops(objects[k], intensity_image=chans[k]):
            z, y, x = r.centroid
            rows.append(dict(object_id=r.label,
                             volume_um3=round(r.area * float(np.prod(spacing)), 2),
                             mean_intensity=round(float(r.intensity_mean), 3),
                             centroid_z_um=round(z * spacing[0], 2),
                             centroid_y_um=round(y * spacing[1], 2),
                             centroid_x_um=round(x * spacing[2], 2)))
        pd.DataFrame(rows).to_csv(out / f"{name}_{k}_objects.csv", index=False)

    # Multichannel stack (Z, C, Y, X) for Fiji / napari: raw + labels.
    stack = np.stack([chans[keys[0]].astype(np.uint16), chans[keys[1]].astype(np.uint16),
                      labels, classes.astype(np.uint16)], axis=1)
    tifffile.imwrite(out / f"{name}_overview.tif", stack, imagej=True, resolution=res,
                     metadata=dict(spacing=spacing[0], unit="um", axes="ZCYX",
                                   Labels=[*keys, "cell_labels", "cell_classes"]))
    df.to_csv(out / f"{name}_cells.csv", index=False)


CLASS_RGB = {1: (0.85, 0.15, 0.85), 2: (0.15, 0.9, 0.2), 3: (1.0, 1.0, 1.0), 4: (0.45, 0.45, 0.45)}


def preview(path, chans, spacing, labels, df, keys, zs=None):
    """Two-color raw image next to the color-coded segmentation, plus an XZ view."""
    a, b = (chans[k].astype(np.float32) for k in keys)
    va, vb = np.percentile(a, 99.9) + 1e-6, np.percentile(b, 99.95) + 1e-6
    nz = labels.shape[0]
    zs = zs or [int(nz * f) for f in (0.3, 0.5, 0.7)]

    def rgb(x, y):
        x, y = np.clip(x / va, 0, 1), np.clip(y / vb, 0, 1)
        return np.dstack([x, y, x])

    # Each cell is drawn in its class color with a little random brightness
    # jitter so neighbouring cells of the same class stay distinguishable.
    rng = np.random.default_rng(0)
    lut = np.zeros((labels.max() + 1, 3))
    for cid, code in zip(df.cell_id, df.class_code):
        lut[cid] = np.array(CLASS_RGB[code]) * rng.uniform(0.55, 1.0)

    def seg_rgb(lab):
        im = lut[lab]
        im[segmentation.find_boundaries(lab, mode="inner")] = 1
        return im

    fig, ax = plt.subplots(len(zs) + 1, 2, figsize=(11, 5.2 * (len(zs) + 1)))
    views = [((z,), f"z={z} ({z * spacing[0]:.1f} µm)", 1) for z in zs]
    y = labels.shape[1] // 2
    views.append(((slice(None), y), f"XZ at y={y}", spacing[0] / spacing[2]))
    for r, (sl, title, asp) in enumerate(views):
        ax[r, 0].imshow(rgb(a[sl], b[sl]), aspect=asp)
        ax[r, 0].set_title(f"raw  {title}")
        ax[r, 1].imshow(seg_rgb(labels[sl]), aspect=asp)
        ax[r, 1].set_title(f"cells  {title}")
    for x in ax.ravel():
        x.axis("off")
    counts = df["class"].value_counts()
    legend = "   ".join(f"{n}: {counts.get(n, 0)}" for n in
                        (f"{keys[0]} only", f"{keys[1]} only", "both", "neither"))
    fig.suptitle(f"{labels.max()} cells — {legend}\n(magenta / green / white / grey)", y=0.998)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


# ------------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("czi", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("results"))
    ap.add_argument("--channels", nargs=2, default=["magenta", "green"], metavar=("A", "B"),
                    help="the two channel colors to use (default: magenta green)")
    ap.add_argument("--bin", type=int, default=2, help="XY binning for tissue mask and seeds")
    ap.add_argument("--smooth", type=float, default=0.4, help="Gaussian sigma, µm")
    ap.add_argument("--tissue-threshold", type=float, default=None,
                    help="absolute membrane intensity for the tissue mask (default: factor × Otsu)")
    ap.add_argument("--tissue-factor", type=float, default=0.35, help="× Otsu for tissue mask")
    ap.add_argument("--tissue-close", type=float, default=3.0, help="gap-closing radius for tissue mask, µm")
    ap.add_argument("--local-window", type=float, default=4.0, help="sigma of local background, µm")
    ap.add_argument("--noise-floor", type=float, default=0.3, help="added to local mean to suppress noise")
    ap.add_argument("--seed-smooth", type=float, default=1.0,
                    help="sigma before seed detection, µm (raise if cells are over-split)")
    ap.add_argument("--seed-h", type=float, default=0.1,
                    help="minimum depth of a seed basin (raise if over-split, lower if merged)")
    ap.add_argument("--edge-margin", type=float, default=2.0,
                    help="ignore seeds closer than this to the tissue edge, µm")
    ap.add_argument("--rim", type=float, default=3.0,
                    help="depth of the tissue edge the background may reclaim (out-of-focus haze), µm")
    ap.add_argument("--min-volume", type=float, default=30.0, help="smallest cell kept, µm³")
    ap.add_argument("--min-radius", type=float, default=1.5,
                    help="drop labels whose thickest point is thinner than this radius, µm")
    ap.add_argument("--min-object", type=float, default=5.0, help="smallest per-channel object kept, µm³")
    ap.add_argument("--threshold-a", type=float, default=None, help="fixed threshold for channel A")
    ap.add_argument("--threshold-b", type=float, default=None, help="fixed threshold for channel B")
    ap.add_argument("--positive-fraction", type=float, nargs=2, default=[0.3, 0.45], metavar=("A", "B"),
                    help="a cell is positive for a channel when at least this fraction of its membrane "
                         "is labelled; above ~0.3 so a cell is not called positive just because a "
                         "labelled neighbour shares one face with it (default: 0.3 0.45)")
    ap.add_argument("--contrast", type=float, default=1.3,
                    help="a voxel counts as labelled membrane when it is this many times brighter "
                         "than its surroundings (and above background noise)")
    p = ap.parse_args()

    t0 = time.time()
    print(f"Reading {p.czi.name}")
    chans, spacing, info = read_czi(p.czi)
    for c in info:
        print(f"  using C{c['index']} {c['name']} ({c['type'] or 'fluorescence'}) as '{c['label']}'")
    print(f"  shape {next(iter(chans.values())).shape} (z, y, x), voxel {tuple(round(s, 4) for s in spacing)} µm")
    keys = p.channels
    for k in keys:
        if k not in chans:
            raise SystemExit(f"channel '{k}' not found; available: {list(chans)}")

    # Match brightness, then merge so cells labelled in either color are found.
    sms = {k: smooth(chans[k], spacing, p.smooth) for k in keys}
    levels = {k: foreground_level(sms[k]) for k in keys}
    scale = levels[keys[0]] / levels[keys[1]]
    print(f"Combining channels ({keys[1]} × {scale:.2f} to match {keys[0]})")
    combined = np.maximum(chans[keys[0]].astype(np.float32), chans[keys[1]].astype(np.float32) * scale)

    print("Segmenting cells")
    labels, tissue = segment_cells(combined, spacing, p)
    del combined

    print("Segmenting each channel")
    masks, objects = {}, {}
    for k, thr in zip(keys, (p.threshold_a, p.threshold_b)):
        masks[k], objects[k], used = channel_mask(sms[k], tissue, spacing, p, thr)
        print(f"  {k}: threshold {used:.2f}, {objects[k].max()} objects, "
              f"{masks[k].sum() * np.prod(spacing):.0f} µm³")

    membranes = {k: labelled_membrane(sms[k], tissue, spacing, p) for k in keys}
    df = score_cells(labels, chans, membranes, keys, spacing, p)
    print("  cell classes:", df["class"].value_counts().to_dict())

    name = p.czi.stem
    save_outputs(p.out, name, chans, spacing, labels, objects, df, keys)
    preview(p.out / f"{name}_preview.png", chans, spacing, labels, df, keys)
    print(f"Done in {time.time() - t0:.0f}s -> {p.out.resolve()}")


if __name__ == "__main__":
    main()
