"""3D two-color cell segmentation of a Zeiss CZI z-stack.

Pipeline
--------
1. Load the two fluorescence channels (for raw Airyscan files the "AiryScan Sum"
   channels are used automatically) plus voxel size from the CZI metadata, and
   subtract each channel's constant offset (the most common value: 0 for most
   files, about 10,000 for processed Airyscan files).
2. Build the membrane image the cells are cut from. By default both channels
   are membrane labels: they are merged (after matching their brightness), so
   cells labelled by either color are found. With --membrane only that channel
   is used, for stacks where the other channel labels something else.
3. Find the tissue outline, place one seed per cell, and grow cells with a 3D
   watershed:
   - default (dense tissue): seeds at the minima of the smoothed membrane
     signal; thin sheet-like labels along the surface (not real cells) are
     dropped.
   - --membrane (separate groups of cells): every group of cells above
     --min-group is kept; bright dots inside the cells (a membrane label also
     marks small internal vesicles) are removed first, then seeds and
     watershed use the membrane signal minus the depth below the group's
     surface, so a seed sits in the middle of each cell.
4. Score every cell by how much of its own membrane is positive in each
   channel and give it a color code: 1 = channel A only, 2 = channel B only,
   3 = both, 4 = neither.
5. Also segment each channel on its own into 3D objects (connected regions),
   and with --spots find small bright spots in one channel and count them
   per cell.
6. Write label volumes (TIFF), per-cell and per-object tables (CSV), a
   two-color overlay figure (PNG), and a multichannel ImageJ TIFF for Fiji/napari.

Usage
-----
    python segment_3d.py path/to/file.czi -o results/
    python segment_3d.py file.czi --channels magenta green --seed-h 0.15
    python segment_3d.py pairs.czi --membrane magenta --spots green
    python segment_3d.py pairs.czi --membrane magenta --spots green --labels pair_7_6_labels.tif   # corrected cells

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
from skimage.feature import hessian_matrix, hessian_matrix_eigvals

CLASS_NAMES = {1: "A only", 2: "B only", 3: "both", 4: "neither"}


# --------------------------------------------------------------------------- I/O


def read_czi(path, t=0):
    """Return {color_name: zyx array} of time point `t`, voxel size (z, y, x) in µm, channel info."""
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
            if st.get("C", 0) not in wanted or st.get("H", 0) or st.get("T", 0) != t:
                continue
            img = e.asimage(czi).asarray().reshape(ny, nx)
            out[wanted[st.get("C", 0)]][st.get("Z", 0)] = img
    return out, spacing, use


def czi_times(path):
    """Acquisition time of every time point, in seconds from the first (0, 1, 2... if not stored)."""
    with czifile.CziFile(path) as czi:
        n = 1 + max(dict(zip(e.dims, e.start)).get("T", 0) for e in czi.filtered_subblock_directory)
        stamps = None
        for att in czi.attachments():
            if att.attachment_entry.name == "TimeStamps":
                stamps = np.asarray(att.data(), float)
    if stamps is None or len(stamps) != n:
        return np.arange(n, dtype=float)
    return stamps - stamps[0]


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


def remove_offset(img):
    """Subtract the most common value, i.e. the constant offset of the background.

    ZEN adds about 10,000 to processed Airyscan images so that no value is
    negative; for most other files the most common value is 0 and nothing
    changes. Returns the image and the offset removed.
    """
    if img.dtype.kind not in "ui":
        return img, 0
    mode = int(np.bincount(img.ravel()[::7]).argmax())
    if mode == 0:
        return img, 0
    return np.clip(img.astype(np.float32) - mode, 0, None), mode


# ------------------------------------------------------------------ processing


def sigma_vox(sigma_um, spacing):
    return tuple(sigma_um / s for s in spacing)


def smooth(img, spacing, sigma_um):
    return filters.gaussian(img.astype(np.float32), sigma_vox(sigma_um, spacing), preserve_range=True)


def foreground_level(sm):
    """Mean intensity of the voxels above Otsu: a robust 'how bright is signal'."""
    return float(sm[sm > filters.threshold_otsu(sm)].mean())


def combine_channels(chans, spacing, keys, smooth_um=0.4, smoothed=None):
    """Both channels in one image: the second scaled to the first's brightness, then the brighter of the two.

    So cells labelled in either color are found. `smoothed`: the channels
    already smoothed by `smooth_um`, if at hand.
    """
    sms = smoothed or {k: smooth(chans[k], spacing, smooth_um) for k in keys}
    scale = foreground_level(sms[keys[0]]) / foreground_level(sms[keys[1]])
    print(f"Combining channels ({keys[1]} × {scale:.2f} to match {keys[0]})")
    return np.maximum(chans[keys[0]].astype(np.float32), chans[keys[1]].astype(np.float32) * scale)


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


def segment_cell_groups(img, spacing, p):
    """Seeded 3D watershed for separate groups of cells in mostly empty space.

    Runs on an XY-binned copy (about 0.28 µm voxels for Airyscan stacks, close
    to the z step) and returns labels at full resolution.
    """
    t = time.time()
    b = p.bin
    small = bin_xy(img, b).astype(np.float32)
    sspacing = (spacing[0], spacing[1] * b, spacing[2] * b)

    # Cell groups: membrane signal above factor × Otsu, gaps closed, holes
    # filled; every group above --min-group is kept, not just the largest.
    s6 = smooth(small, sspacing, 0.6)
    thr = p.tissue_threshold or filters.threshold_otsu(s6) * p.tissue_factor
    tissue = morphology.remove_small_objects(s6 > thr, max_size=200)
    pad = int(np.ceil(p.tissue_close / min(sspacing))) + 1
    tissue = ndi.binary_closing(np.pad(tissue, pad), structure=ellipsoid(p.tissue_close, sspacing))
    tissue = ndi.binary_fill_holes(tissue[pad:-pad, pad:-pad, pad:-pad])
    for z in range(tissue.shape[0]):
        tissue[z] = ndi.binary_fill_holes(tissue[z])
    groups, _ = ndi.label(tissue)
    size = np.bincount(groups.ravel()) * np.prod(sspacing)
    size[0] = 0
    tissue = (size >= p.min_group)[groups]
    print(f"  groups above {p.min_group:.0f} µm³: {int((size >= p.min_group).sum())}, "
          f"{tissue.mean() * 100:.1f}% of volume ({time.time() - t:.0f}s)")

    # Bright dots: all three Hessian eigenvalues negative (a blob, not a
    # sheet). The top --dot-fraction of tissue voxels by this score are
    # replaced by the local mean of the remaining voxels.
    sig = [p.dot_size / s for s in sspacing]
    ev = hessian_matrix_eigvals(hessian_matrix(small, sigma=sig, order="rc", use_gaussian_derivatives=False))
    blob = np.where(ev[0] < 0, -ev[0], 0)
    del ev
    dots = ndi.binary_dilation(blob > np.percentile(blob[tissue], 100 * (1 - p.dot_fraction))) & tissue
    keep = (~dots).astype(np.float32)
    fill_sig = sigma_vox(0.8, sspacing)
    fill = ndi.gaussian_filter(small * keep, fill_sig) / np.maximum(ndi.gaussian_filter(keep, fill_sig), 1e-3)
    clean = np.where(dots, fill, small).astype(np.float32)
    print(f"  bright dots removed: {dots[tissue].mean() * 100:.1f}% of tissue ({time.time() - t:.0f}s)")

    # Landscape: membrane signal (scaled to its 99th percentile) minus depth
    # below the group surface / --depth-scale. Membranes are ridges, cell
    # middles are basins, and the depth term keeps one basin per cell.
    memb = smooth(clean, sspacing, p.seed_smooth)
    memb /= np.percentile(memb[tissue], 99)
    depth = ndi.distance_transform_edt(tissue, sampling=sspacing)
    land = memb - smooth(depth, sspacing, 0.5) / p.depth_scale
    markers, nseeds = ndi.label(morphology.h_minima(land, p.seed_h) & tissue & (depth > 1.0))
    labels = segmentation.watershed(land, markers, mask=tissue)
    min_vox = int(p.min_volume / np.prod(sspacing))
    labels = morphology.remove_small_objects(labels, max_size=min_vox - 1)
    labels, _, _ = segmentation.relabel_sequential(labels)
    print(f"  seeds: {nseeds}, cells: {labels.max()} ({time.time() - t:.0f}s)")

    # Back to full resolution with smooth faces: every voxel goes to the cell
    # whose Gaussian-smoothed indicator (--face-smooth) is largest there. This
    # irons out the zig-zag a watershed boundary takes through a noisy
    # membrane image and the 2 × 2 blocks of the binning, while the outline
    # of each group is kept (smoothed only by 0.3 µm).
    full, tissue_full = vote_labels(labels, tissue, sspacing, b, img.shape, p.face_smooth)
    print(f"  faces smoothed and upsampled ({time.time() - t:.0f}s)")
    return full, tissue_full


def vote_labels(labels, tissue, sspacing, b, shape, sigma_um):
    """Upsample binned labels by `b` in XY with smoothed, label-wise voting."""
    def up(arr, sl_full):
        return ndi.zoom(arr, (1, b, b), order=1, grid_mode=True, mode="nearest")[
            :, : sl_full[1].stop - sl_full[1].start, : sl_full[2].stop - sl_full[2].start]

    outer = up(smooth(tissue.astype(np.float32), sspacing, 0.3), (slice(0, shape[0]),) +
               (slice(0, shape[1]), slice(0, shape[2]))) > 0.5
    outer = np.pad(outer, [(0, s - o) for s, o in zip(shape, outer.shape)])
    best = np.zeros(shape, np.float32)
    full = np.zeros(shape, np.uint16)
    pad = [int(np.ceil(3 * sigma_um / s)) + 1 for s in sspacing]
    for cid, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        sl = tuple(slice(max(s.start - d, 0), min(s.stop + d, n))
                   for s, d, n in zip(sl, pad, labels.shape))
        ind = smooth((labels[sl] == cid).astype(np.float32), sspacing, sigma_um)
        sl_full = (sl[0], slice(sl[1].start * b, min(sl[1].stop * b, shape[1])),
                   slice(sl[2].start * b, min(sl[2].stop * b, shape[2])))
        ind = up(ind, sl_full)
        win = ind > best[sl_full]
        best[sl_full][win] = ind[win]
        full[sl_full][win] = cid
    full[~outer] = 0
    # A cell that lost its only voxels to neighbours leaves a gap in the ids.
    full, _, _ = segmentation.relabel_sequential(full)
    return full.astype(np.uint16), outer


def find_spots(img, cells, spacing, p):
    """Small bright spots: difference of Gaussians above median + k × MAD inside cells."""
    dog = smooth(img, spacing, 0.15) - smooth(img, spacing, 0.6)
    inside = cells > 0
    vals = dog[inside]
    med = np.median(vals)
    mad = 1.4826 * np.median(np.abs(vals - med))
    mask = (dog > med + p.spot_k * mad) & inside
    spots, n = ndi.label(mask)
    size = np.bincount(spots.ravel())
    ok = size >= p.spot_min_voxels
    ok[0] = False
    ids = np.nonzero(ok)[0]
    if not len(ids):
        return pd.DataFrame(columns=["spot_id", "cell_id", "volume_um3", "peak", "z_um", "y_um", "x_um"])
    com = np.array(ndi.center_of_mass(mask, spots, ids))
    peak = ndi.maximum(img, spots, ids)
    cell = cells[tuple(np.round(com).astype(int).T)]
    return pd.DataFrame(dict(
        spot_id=np.arange(1, len(ids) + 1), cell_id=cell,
        volume_um3=(size[ids] * np.prod(spacing)).round(4), peak=np.round(peak, 1),
        z_um=(com[:, 0] * spacing[0]).round(3), y_um=(com[:, 1] * spacing[1]).round(3),
        x_um=(com[:, 2] * spacing[2]).round(3)))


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


def preview(path, chans, spacing, labels, df, keys, zs=None, by_cell=False):
    """Two-color raw image next to the color-coded segmentation, plus an XZ view.

    Cells are drawn in their class color, or with `by_cell` each in its own
    color with its id (for a few separate cells, where classes say little).
    """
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
    if by_cell:
        lut[1:] = plt.get_cmap("tab10")(np.arange(labels.max()) % 10)[:, :3]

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
        if by_cell:
            ids, n = np.unique(labels[sl], return_counts=True)
            ids = ids[(ids > 0) & (n > 400)]
            for cid, ctr in zip(ids, ndi.center_of_mass(labels[sl] > 0, labels[sl], ids)):
                ax[r, 1].text(ctr[1], ctr[0], str(cid), color="white", fontsize=11,
                              ha="center", va="center", weight="bold")
    for x in ax.ravel():
        x.axis("off")
    counts = df["class"].value_counts()
    legend = "   ".join(f"{n}: {counts.get(n, 0)}" for n in
                        (f"{keys[0]} only", f"{keys[1]} only", "both", "neither"))
    if by_cell:
        fig.suptitle(f"{labels.max()} cells (one color each)", y=0.998)
    else:
        fig.suptitle(f"{labels.max()} cells — {legend}\n(magenta / green / white / grey)", y=0.998)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


# ------------------------------------------------------------------------ main


def options(argv=None):
    """The command-line options (also for scripts: options(["stack.czi", "--seed-h", "0.03"]))."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("czi", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("results"))
    ap.add_argument("--channels", nargs=2, default=["magenta", "green"], metavar=("A", "B"),
                    help="the two channel colors to use (default: magenta green)")
    ap.add_argument("--bin", type=int, default=2, help="XY binning for tissue mask and seeds")
    ap.add_argument("--smooth", type=float, default=0.4, help="Gaussian sigma, µm")
    ap.add_argument("--tissue-threshold", type=float, default=None,
                    help="absolute membrane intensity for the tissue mask (default: factor × Otsu)")
    ap.add_argument("--membrane", default=None, metavar="COLOR",
                    help="cut cells from this channel only and treat the stack as separate groups of "
                         "cells (default: merge both channels, dense tissue)")
    ap.add_argument("--unet", type=Path, default=None, metavar="MODEL",
                    help="find the cells with a trained 3D U-Net (unet_3d.py, e.g. models/unet3d_synthetic.pt) instead "
                         "of the seeded watershed on the image; reads --membrane, else both channels combined")
    ap.add_argument("--unet-seed-h", type=float, default=1.0,
                    help="with --unet: seed depth, µm of distance to the nearest face (lower splits more)")
    ap.add_argument("--labels", type=Path, default=None,
                    help="cell label volume to use instead of segmenting, e.g. one corrected with "
                         "angles_3d.py --face-points; classes, objects, spots and preview are redone")
    ap.add_argument("--spots", default=None, metavar="COLOR",
                    help="find small bright spots in this channel and count them per cell")
    ap.add_argument("--tissue-factor", type=float, default=None,
                    help="× Otsu for tissue mask (default: 0.35, or 0.6 with --membrane)")
    ap.add_argument("--tissue-close", type=float, default=None,
                    help="gap-closing radius for tissue mask, µm (default: 3, or 1 with --membrane, "
                         "where a larger radius also fills the groove where two cells meet)")
    ap.add_argument("--local-window", type=float, default=4.0, help="sigma of local background, µm")
    ap.add_argument("--noise-floor", type=float, default=0.3, help="added to local mean to suppress noise")
    ap.add_argument("--seed-smooth", type=float, default=1.0,
                    help="sigma before seed detection, µm (raise if cells are over-split)")
    ap.add_argument("--seed-h", type=float, default=None,
                    help="minimum depth of a seed basin (raise if over-split, lower if merged; "
                         "default: 0.1, or 0.2 with --membrane)")
    ap.add_argument("--edge-margin", type=float, default=2.0,
                    help="ignore seeds closer than this to the tissue edge, µm")
    ap.add_argument("--rim", type=float, default=3.0,
                    help="depth of the tissue edge the background may reclaim (out-of-focus haze), µm")
    ap.add_argument("--min-volume", type=float, default=30.0, help="smallest cell kept, µm³")
    ap.add_argument("--min-radius", type=float, default=1.5,
                    help="drop labels whose thickest point is thinner than this radius, µm")
    ap.add_argument("--min-group", type=float, default=500.0,
                    help="with --membrane: smallest group of cells kept, µm³")
    ap.add_argument("--dot-size", type=float, default=0.5,
                    help="with --membrane: scale of the bright dots removed from the membrane image, µm")
    ap.add_argument("--dot-fraction", type=float, default=0.05,
                    help="with --membrane: fraction of tissue voxels treated as bright dots")
    ap.add_argument("--depth-scale", type=float, default=4.0,
                    help="with --membrane: depth below the group surface worth one membrane-height, µm")
    ap.add_argument("--face-smooth", type=float, default=1.0,
                    help="with --membrane: smoothing of the faces between touching cells, µm")
    ap.add_argument("--spot-k", type=float, default=6.0,
                    help="spot threshold: median + k × MAD of the band-passed spot channel inside cells")
    ap.add_argument("--spot-min-voxels", type=int, default=4, help="smallest spot kept, voxels")
    ap.add_argument("--min-object", type=float, default=5.0, help="smallest per-channel object kept, µm³")
    ap.add_argument("--time", nargs="+", default=None, metavar="T",
                    help="time points to segment, from 0, or 'all'; each gets its own outputs "
                         "(<name>_t00_...) and <name>_times.csv lists their times (default: the first only)")
    ap.add_argument("--preview-z", type=int, nargs="+", default=None, metavar="Z",
                    help="z planes shown in the preview (default: at 30, 50 and 70 %% depth)")
    ap.add_argument("--threshold-a", type=float, default=None, help="fixed threshold for channel A")
    ap.add_argument("--threshold-b", type=float, default=None, help="fixed threshold for channel B")
    ap.add_argument("--positive-fraction", type=float, nargs=2, default=[0.3, 0.45], metavar=("A", "B"),
                    help="a cell is positive for a channel when at least this fraction of its membrane "
                         "is labelled; above ~0.3 so a cell is not called positive just because a "
                         "labelled neighbour shares one face with it (default: 0.3 0.45)")
    ap.add_argument("--contrast", type=float, default=1.3,
                    help="a voxel counts as labelled membrane when it is this many times brighter "
                         "than its surroundings (and above background noise)")
    p = ap.parse_args(argv)
    if p.tissue_factor is None:
        p.tissue_factor = 0.6 if p.membrane else 0.35
    if p.seed_h is None:
        p.seed_h = 0.2 if p.membrane else 0.1
    if p.tissue_close is None:
        p.tissue_close = 1.0 if p.membrane else 3.0
    return p


def main():
    p = options()

    if p.time is None:
        segment_time_point(p, 0, p.czi.stem)
        return
    times = czi_times(p.czi)
    use = range(len(times)) if p.time == ["all"] else [int(x) for x in p.time]
    if any(not 0 <= t < len(times) for t in use):
        raise SystemExit(f"{p.czi.name} has time points 0 to {len(times) - 1}")
    p.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(t=list(use), time_s=np.round(times[list(use)], 3))).to_csv(
        p.out / f"{p.czi.stem}_times.csv", index=False)
    for t in use:
        print(f"=== time point {t} ({times[t]:.0f} s)")
        segment_time_point(p, t, f"{p.czi.stem}_t{t:02d}")


def segment_time_point(p, t, name):
    """Segment one time point of p.czi and write its outputs under `name`."""
    t0 = time.time()
    print(f"Reading {p.czi.name}")
    chans, spacing, info = read_czi(p.czi, t)
    for c in info:
        print(f"  using C{c['index']} {c['name']} ({c['type'] or 'fluorescence'}) as '{c['label']}'")
    print(f"  shape {next(iter(chans.values())).shape} (z, y, x), voxel {tuple(round(s, 4) for s in spacing)} µm")
    keys = p.channels
    for k in [*keys, p.membrane, p.spots]:
        if k is not None and k not in keys:
            raise SystemExit(f"channel '{k}' not among --channels; available: {list(chans)}")
    for k in keys:
        chans[k], offset = remove_offset(chans[k])
        if offset:
            print(f"  {k}: removed constant offset {offset}")

    sms = {k: smooth(chans[k], spacing, p.smooth) for k in keys}
    if p.labels:
        labels = tifffile.imread(p.labels)
        if labels.shape != chans[keys[0]].shape:
            raise SystemExit(f"{p.labels.name} is {labels.shape}, the image is {chans[keys[0]].shape}")
        print(f"Using the cells in {p.labels.name}: {len(np.unique(labels)) - 1}")
        tissue = labels > 0
    elif p.unet:
        import unet_3d

        image = chans[p.membrane] if p.membrane else combine_channels(chans, spacing, keys, p.smooth, sms)
        print(f"Segmenting cells with the 3D U-Net in {p.unet}")
        labels, tissue = unet_3d.segment(image, spacing, p.unet, p.min_volume, p.unet_seed_h)
        del image
    elif p.membrane:
        print(f"Segmenting cell groups from {p.membrane}")
        labels, tissue = segment_cell_groups(chans[p.membrane], spacing, p)
    else:
        combined = combine_channels(chans, spacing, keys, p.smooth, sms)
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

    if p.spots:
        print(f"Finding {p.spots} spots")
        spots = find_spots(chans[p.spots], labels, spacing, p)
        counts = spots.groupby("cell_id").size()
        df[f"{p.spots}_spots"] = df.cell_id.map(counts).fillna(0).astype(int)
        df[f"{p.spots}_mean"] = np.round(ndi.mean(chans[p.spots], labels, df.cell_id), 2)
        p.out.mkdir(parents=True, exist_ok=True)
        spots.to_csv(p.out / f"{name}_{p.spots}_spots.csv", index=False)
        print(f"  {len(spots)} spots in {int((counts > 0).sum())} cells")
    save_outputs(p.out, name, chans, spacing, labels, objects, df, keys)
    preview(p.out / f"{name}_preview.png", chans, spacing, labels, df, keys, zs=p.preview_z,
            by_cell=bool(p.membrane))
    print(f"Done in {time.time() - t0:.0f}s -> {p.out.resolve()}")


if __name__ == "__main__":
    main()
