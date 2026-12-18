"""Deep-learning 3D segmentation: a 3D U-Net finds the faces between cells, a seeded watershed splits them.

The network reads the membrane image, binned in x and y to voxels of about
0.42 µm (as segment_3d.py does for its seeds), and gives two probabilities
per voxel: that it lies on a face between cells (or the tissue's outer
surface), and that it lies inside the tissue. Cells are then the basins of a
watershed on the face probability, seeded at the middles of the regions the
faces enclose, run at full resolution.

Training data are synthetic tissues with known cells
(synthetic.membrane_tissue: faint faces, haze, puncta, blur, depth loss,
photon noise) and, optionally, real stacks with checked labels (`--pairs`).
Training runs on a GPU when there is one (on a cluster: hpc/train_unet.sbatch,
with checkpoints so a preempted job resumes) and on the CPU otherwise.

    python unet_3d.py train -o models/run1 --iterations 1500           # CPU: about half an hour
    python unet_3d.py predict results/stack_overview.tif models/unet3d_synthetic.pt -o results_unet
    python segment_3d.py stack.czi --unet models/unet3d_synthetic.pt               # the whole pipeline with it
"""

import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi
from skimage import morphology, segmentation
from torch import nn
from torch.nn import functional as F

TARGET_XY_UM = 0.42  # x/y voxel size the network sees


# ------------------------------------------------------------------ model


class Block(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm3d(cout), nn.ReLU(inplace=True),
                         nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm3d(cout), nn.ReLU(inplace=True))


class UNet3D(nn.Module):
    """3D U-Net (Çiçek et al. 2016): `levels` resolutions, `base` × 2^level channels, 2 outputs (faces, tissue).

    Input sizes must be multiples of 2^(levels - 1).
    """

    def __init__(self, base=12, levels=4):
        super().__init__()
        ch = [base * 2 ** k for k in range(levels)]
        self.down = nn.ModuleList([Block(1, ch[0])] + [Block(ch[k - 1], ch[k]) for k in range(1, levels)])
        self.up = nn.ModuleList([nn.ConvTranspose3d(ch[k], ch[k - 1], 2, stride=2) for k in range(levels - 1, 0, -1)])
        self.merge = nn.ModuleList([Block(2 * ch[k - 1], ch[k - 1]) for k in range(levels - 1, 0, -1)])
        self.head = nn.Conv3d(ch[0], 2, 1)
        self.config = dict(base=base, levels=levels)

    def forward(self, x):
        skips = []
        for k, block in enumerate(self.down):
            x = block(x if k == 0 else F.max_pool3d(x, 2))
            skips.append(x)
        for up, merge, skip in zip(self.up, self.merge, reversed(skips[:-1])):
            x = merge(torch.cat([up(x), skip], 1))
        return self.head(x)


# ------------------------------------------------------------------ data


def bin_factor(spacing):
    return max(1, int(round(TARGET_XY_UM / spacing[1])))


def prepare(img, spacing):
    """Binned (x, y) and normalized image the network reads, its voxel size and the bin factor."""
    from segment_3d import bin_xy

    b = bin_factor(spacing)
    x = bin_xy(np.asarray(img, np.float32), b)
    lo, hi = np.percentile(x[::2, ::2, ::2], [1, 99.8])
    x = ((x - lo) / max(hi - lo, 1e-6)).astype(np.float32)
    return x, (spacing[0], spacing[1] * b, spacing[2] * b), b


def targets(labels):
    """Training targets from a label volume at the network's voxel size: faces, tissue (uint8, 2 × z × y × x)."""
    tissue = labels > 0
    faces = segmentation.find_boundaries(labels, mode="thick") & tissue
    return np.stack([faces, tissue]).astype(np.uint8)


def synthetic_example(seed, shape=(64, 256, 256), spacing=(0.29, 0.21, 0.21)):
    """One synthetic training volume (image, targets) at the network's voxel size."""
    from synthetic import membrane_tissue

    rng = np.random.default_rng(seed)
    img, labels = membrane_tissue(shape, spacing, cell_um=rng.uniform(9.0, 14.0), rng=rng)
    x, _, b = prepare(img, spacing)
    return x, targets(labels[:, ::b, ::b][:, : x.shape[1], : x.shape[2]])


def real_example(image_path, labels_path):
    """A real stack with checked labels: a 3D image TIFF (or segment_3d.py's overview) and its label TIFF."""
    from mesh_3d import read_labels

    img, spacing = read_image(image_path)
    labels, _ = read_labels(labels_path)
    x, _, b = prepare(img, spacing)
    return x, targets(labels[:, ::b, ::b][:, : x.shape[1], : x.shape[2]])


def read_image(path):
    """Membrane image and voxel size from a TIFF: a 3D image, or segment_3d.py's overview (channels combined)."""
    import tifffile

    from segment_3d import combine_channels

    with tifffile.TiffFile(path) as tif:
        arr = tif.asarray()
        axes = tif.series[0].axes
        ij = tif.imagej_metadata or {}
        xres = tif.pages[0].tags["XResolution"].value
    dx = xres[1] / xres[0]
    spacing = (float(ij.get("spacing", dx)), dx, dx)
    if arr.ndim == 4 and axes.startswith("ZC"):  # overview: two raw channels, labels, classes
        names = list(ij.get("Labels", []))[:2] or ["a", "b"]
        return combine_channels({n: arr[:, k] for k, n in enumerate(names)}, spacing, names), spacing
    return arr.astype(np.float32), spacing


class Patches:
    """Random training patches from a few volumes, with flips, turns and intensity changes.

    `real`: further volumes (real stacks with checked labels) that a share
    `real_share` of the patches comes from.
    """

    def __init__(self, examples, patch=(32, 64, 64), tissue_share=0.8, real=(), real_share=0.5):
        self.examples, self.patch, self.tissue_share = examples, np.asarray(patch), tissue_share
        self.real, self.real_share = list(real), real_share if real else 0.0
        for x, _ in [*examples, *self.real]:
            if np.any(np.asarray(x.shape) < self.patch):
                raise ValueError(f"volume {x.shape} smaller than the patch {tuple(patch)}")

    def sample(self, n, rng):
        xs, ys = [], []
        for _ in range(n):
            pool = self.real if rng.random() < self.real_share else self.examples
            x, y = pool[rng.integers(len(pool))]
            hi = np.asarray(x.shape) - self.patch
            if rng.random() < self.tissue_share:  # centered on a tissue voxel
                idx = np.flatnonzero(y[1].ravel()[::97]) * 97
                c = np.unravel_index(idx[rng.integers(len(idx))], x.shape) if len(idx) else hi // 2
                start = np.clip(np.asarray(c) - self.patch // 2, 0, hi)
            else:
                start = np.array([rng.integers(h + 1) for h in hi])
            sl = tuple(slice(s, s + p) for s, p in zip(start, self.patch))
            px, py = x[sl], y[(slice(None),) + sl]
            for ax in range(3):
                if rng.random() < 0.5:
                    px, py = np.flip(px, ax), np.flip(py, ax + 1)
            k = rng.integers(4)  # x and y voxels are the same size, so turns in the plane are allowed
            px, py = np.rot90(px, k, (1, 2)), np.rot90(py, k, (2, 3))
            px = px * rng.uniform(0.7, 1.3) + rng.uniform(-0.1, 0.1)
            px = np.sign(px) * np.abs(px) ** rng.uniform(0.8, 1.25)
            px = px + rng.normal(0, rng.uniform(0, 0.08), px.shape)
            xs.append(np.ascontiguousarray(px[None], np.float32))
            ys.append(np.ascontiguousarray(py, np.float32))
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def loss_fn(logits, y, face_weight=3.0):
    """Binary cross-entropy on both outputs (faces weighted up, they are thin) plus Dice on the faces."""
    w = torch.tensor([face_weight, 1.0], device=logits.device).view(1, 2, 1, 1, 1)
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=w)
    p, t = torch.sigmoid(logits[:, 0]), y[:, 0]
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return bce + dice


# ------------------------------------------------------------------ prediction


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = UNet3D(**ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval()


def window(shape):
    """Blending weights for one tile: highest in the middle, small but nonzero at the edges."""
    ws = [np.minimum(np.arange(n) + 1, np.arange(n)[::-1] + 1) / ((n + 1) / 2) for n in shape]
    return np.clip(ws[0][:, None, None] * ws[1][None, :, None] * ws[2][None, None, :], 1e-3, None).astype(np.float32)


@torch.no_grad()
def probabilities(model, x, tile=(32, 128, 128), overlap=(8, 32, 32), device="cpu"):
    """Face and tissue probabilities (2, z, y, x) of a whole volume, predicted tile by tile and blended."""
    model.eval()
    m = 2 ** (model.config["levels"] - 1)
    tile = [max(m, min(t, -(-n // m) * m)) for t, n in zip(tile, x.shape)]  # no bigger than needed
    pad = [max(0, t - n) for t, n in zip(tile, x.shape)]
    xp = np.pad(x, [(0, p) for p in pad], mode="reflect")
    out = np.zeros((2,) + xp.shape, np.float32)
    wsum = np.zeros(xp.shape, np.float32)
    w = window(tile)
    starts = []
    for n, t, o in zip(xp.shape, tile, overlap):
        step = max(1, t - o)
        s = list(range(0, n - t + 1, step))
        if s[-1] != n - t:
            s.append(n - t)
        starts.append(s)
    for z in starts[0]:
        for y in starts[1]:
            for x0 in starts[2]:
                sl = (slice(z, z + tile[0]), slice(y, y + tile[1]), slice(x0, x0 + tile[2]))
                inp = torch.from_numpy(np.ascontiguousarray(xp[sl]))[None, None].to(device)
                prob = torch.sigmoid(model(inp))[0].float().cpu().numpy()
                out[(slice(None),) + sl] += prob * w
                wsum[sl] += w
    out /= wsum
    return out[:, : x.shape[0], : x.shape[1], : x.shape[2]]


def cells_from(prob, spacing, b, full_shape, min_volume=30.0, seed_h=1.0, face_level=0.5):
    """Cell labels (full resolution) and tissue mask from the network's probabilities.

    Seeds: the middles of the regions between faces, as h-maxima (`seed_h`, µm)
    of the distance to the nearest face. Each cell is the watershed basin of
    its seed on the face probability, inside the tissue.
    """
    from segment_3d import unbin_xy

    faces, tissue = prob[0], prob[1] > 0.5
    tissue = morphology.remove_small_objects(tissue, max_size=int(min_volume / np.prod(spacing)))
    inside = tissue & (faces < face_level)
    dist = ndi.distance_transform_edt(inside, sampling=spacing)
    markers, n = ndi.label(morphology.h_maxima(ndi.gaussian_filter(dist, 1.0), seed_h) & inside)
    # A region closed off by faces all round but too thin for a seed (a cell cut by the
    # stack's side, a small cell) is a seed of its own.
    regions, n_regions = ndi.label(inside)
    seeded = np.zeros(n_regions + 1, bool)
    seeded[np.unique(regions[markers > 0])] = True
    big = np.bincount(regions.ravel(), minlength=n_regions + 1) * np.prod(spacing) >= min_volume / 2
    extra = ~seeded & big
    extra[0] = False
    ids = np.cumsum(extra) + n
    markers = np.where(extra[regions], ids[regions], markers)
    if b > 1:
        zoom = [f / s for f, s in zip(full_shape, faces.shape)]
        faces = ndi.zoom(faces, zoom, order=1)[: full_shape[0], : full_shape[1], : full_shape[2]]
        tissue = unbin_xy(tissue, b, full_shape)
        markers = unbin_xy(markers, b, full_shape) * tissue
        spacing = (spacing[0], spacing[1] / b, spacing[2] / b)
    labels = segmentation.watershed(faces, markers, mask=tissue)
    labels = morphology.remove_small_objects(labels, max_size=int(min_volume / np.prod(spacing)) - 1)
    labels, _, _ = segmentation.relabel_sequential(labels)
    return labels.astype(np.uint16 if labels.max() < 2 ** 16 else np.uint32), labels > 0


def segment(img, spacing, model_path, min_volume=30.0, seed_h=1.0, device=None):
    """Cells of one membrane image (z, y, x) with a trained model: (labels, tissue mask)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    model = load(model_path, device)
    x, sp, b = prepare(img, spacing)
    prob = probabilities(model, x, device=device)
    print(f"  U-Net on {x.shape} voxels of {tuple(round(s, 3) for s in sp)} µm ({time.time() - t0:.0f}s, {device})")
    labels, tissue = cells_from(prob, sp, b, img.shape, min_volume, seed_h)
    print(f"  cells: {labels.max()} ({time.time() - t0:.0f}s)")
    return labels, tissue


# ------------------------------------------------------------------ training


def build_examples(seeds, workers, shape=(64, 256, 256)):
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    make = partial(synthetic_example, shape=tuple(shape))
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            return list(ex.map(make, seeds))
    return [make(s) for s in seeds]


def scores(truth, pred, iou=0.5, min_voxels=0):
    """Cell-by-cell agreement of a segmentation with the truth (label volumes of the same shape).

    A predicted cell matches a true one when their IoU is above `iou` (above
    0.5 a match is one to one). Also counts merges (a predicted cell holding
    most of two or more true cells) and splits (a true cell holding most of
    two or more predicted cells). True cells under `min_voxels` (slivers
    where a cell is cut by the stack's side) are left out.
    """
    t, p = truth.ravel().astype(np.int64), pred.ravel().astype(np.int64)
    nt, npred = int(t.max()) + 1, int(p.max()) + 1
    pairs, inter = np.unique(t * npred + p, return_counts=True)
    ti, pi = pairs // npred, pairs % npred
    st, sp = np.bincount(t, minlength=nt), np.bincount(p, minlength=npred)
    real = st >= max(min_voxels, 1)
    keep = (ti > 0) & (pi > 0) & real[ti]
    ti, pi, inter = ti[keep], pi[keep], inter[keep]
    ious = inter / (st[ti] + sp[pi] - inter)
    matched = ious > iou
    n_true, n_pred, tp = int(real[1:].sum()), int((sp[1:] > 0).sum()), int(matched.sum())
    merged = int((np.bincount(pi[inter / st[ti] > 0.5], minlength=npred) >= 2).sum())
    split = int((np.bincount(ti[inter / sp[pi] > 0.5], minlength=nt) >= 2).sum())
    return dict(true_cells=n_true, found_cells=n_pred, matched=tp, precision=tp / max(n_pred, 1),
                recall=tp / max(n_true, 1), f1=2 * tp / max(n_true + n_pred, 1),
                mean_iou=float(ious[matched].mean()) if tp else 0.0, merged=merged, split=split)


def face_f1(prob, y):
    p, t = prob[0] > 0.5, y[0] > 0
    tp = (p & t).sum()
    return float(2 * tp / max(p.sum() + t.sum(), 1))


def train(p):
    out = p.out
    out.mkdir(parents=True, exist_ok=True)
    device = p.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(p.seed)
    data = out / "data.npz"
    if data.exists():
        z = np.load(data)
        train_ex = [(z[f"x{k}"], z[f"y{k}"]) for k in range(int(z["n_train"]))]
        val_ex = [(z[f"vx{k}"], z[f"vy{k}"]) for k in range(int(z["n_val"]))]
        real_ex = [(z[f"rx{k}"], z[f"ry{k}"]) for k in range(int(z["n_real"]))]
    else:
        t0 = time.time()
        train_ex = build_examples(range(p.seed * 1000, p.seed * 1000 + p.synthetic), p.workers, p.shape)
        val_ex = build_examples(range(10 ** 6 + p.seed * 1000, 10 ** 6 + p.seed * 1000 + p.val), p.workers, p.shape)
        real_ex = [real_example(img, lab) for img, lab in p.pairs or []]
        arrays = {}
        for tag, exs in (("", train_ex), ("v", val_ex), ("r", real_ex)):
            for k, (x, y) in enumerate(exs):
                arrays[f"{tag}x{k}"], arrays[f"{tag}y{k}"] = x, y
        np.savez(data, n_train=len(train_ex), n_val=len(val_ex), n_real=len(real_ex), **arrays)
        print(f"{len(train_ex)} synthetic training, {len(val_ex)} validation and {len(real_ex)} real volumes "
              f"({time.time() - t0:.0f}s)", flush=True)
    patches = Patches(train_ex, p.patch, real=real_ex, real_share=p.real_share)

    model = UNet3D(p.base, p.levels).to(device)
    if p.init:  # fine-tune a trained model (its own sizes win over --base and --levels)
        ck = torch.load(p.init, map_location=device, weights_only=False)
        model = UNet3D(**ck["config"]).to(device)
        model.load_state_dict(ck["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=p.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=p.lr, total_steps=p.iterations, pct_start=0.05)
    amp = p.amp and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, history = 0, []
    ckpt = out / "checkpoint.pt"
    if ckpt.exists():  # resume, e.g. after a cluster job was stopped at its time limit
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, history = ck["iteration"], ck["history"]
        print(f"resuming at iteration {start}", flush=True)
    rng = np.random.default_rng(p.seed + start)

    stop = {"now": False}

    def on_signal(signum, frame):  # Slurm sends one before the time limit (#SBATCH --signal)
        stop["now"] = True

    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, on_signal)

    def save(it):
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), iteration=it, history=history, config=model.config),
                   ckpt.with_suffix(".tmp"))
        ckpt.with_suffix(".tmp").replace(ckpt)

    t0, running = time.time(), []
    it = start
    for it in range(start, p.iterations):
        model.train()
        x, y = patches.sample(p.batch, rng)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = model(x)
        loss = loss_fn(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        running.append(loss.item())
        done = it + 1
        if done % p.val_every == 0 or done == p.iterations:
            model.eval()
            f1 = [face_f1(probabilities(model, vx, device=device), vy) for vx, vy in val_ex]
            row = dict(iteration=done, train_loss=float(np.mean(running)), val_face_f1=float(np.mean(f1)),
                       lr=sched.get_last_lr()[0], minutes=round((time.time() - t0) / 60, 1))
            history.append(row)
            running = []
            print(json.dumps(row), flush=True)
        if p.stop_after and done - start >= p.stop_after:
            stop["now"] = True
        if done % p.save_every == 0 or stop["now"]:
            save(done)
        if stop["now"]:
            print(f"stopped at iteration {done}; run the same command again to resume", flush=True)
            return
    save(p.iterations)
    torch.save(dict(model=model.state_dict(), config=model.config, history=history,
                    trained=dict(iterations=p.iterations, batch=p.batch, patch=list(p.patch),
                                 synthetic=p.synthetic, pairs=[list(map(str, x)) for x in p.pairs or []],
                                 real_share=p.real_share, init=str(p.init) if p.init else None,
                                 target_xy_um=TARGET_XY_UM, device=device)), out / "model.pt")
    import pandas as pd

    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    print(f"-> {out / 'model.pt'}, history.csv")


def predict(p):
    import tifffile

    img, spacing = read_image(p.image)
    labels, _ = segment(img, spacing, p.model, p.min_volume, p.seed_h)
    p.out.mkdir(parents=True, exist_ok=True)
    name = p.image.name.replace("_overview.tif", "").replace(".tif", "")
    path = p.out / f"{name}_cell_labels.tif"
    tifffile.imwrite(path, labels, imagej=True, compression="zlib", resolution=(1 / spacing[2], 1 / spacing[1]),
                     metadata=dict(spacing=spacing[0], unit="um", axes="ZYX"))
    print(f"-> {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train on synthetic tissues (and optional real stacks)")
    t.add_argument("-o", "--out", type=Path, required=True, help="folder for data, checkpoints and the model")
    t.add_argument("--iterations", type=int, default=1500)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--patch", type=int, nargs=3, default=[32, 64, 64], metavar=("Z", "Y", "X"))
    t.add_argument("--base", type=int, default=12, help="channels at the first level")
    t.add_argument("--levels", type=int, default=4)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--synthetic", type=int, default=24, help="synthetic training volumes")
    t.add_argument("--val", type=int, default=4, help="synthetic validation volumes")
    t.add_argument("--shape", type=int, nargs=3, default=[64, 256, 256], metavar=("Z", "Y", "X"),
                   help="size of each synthetic volume, voxels of 0.29 × 0.21 × 0.21 µm")
    t.add_argument("--pairs", nargs=2, action="append", type=Path, metavar=("IMAGE", "LABELS"),
                   help="add a real stack with checked labels (repeatable): a 3D image TIFF or segment_3d.py's "
                        "overview, and its label TIFF")
    t.add_argument("--real-share", type=float, default=0.5, help="with --pairs: share of patches from them")
    t.add_argument("--init", type=Path, default=None, metavar="MODEL",
                   help="start from a trained model (fine-tuning), e.g. one trained on synthetic data")
    t.add_argument("--val-every", type=int, default=250)
    t.add_argument("--save-every", type=int, default=250)
    t.add_argument("--workers", type=int, default=4, help="processes making the synthetic volumes")
    t.add_argument("--amp", action="store_true", help="mixed precision on a GPU")
    t.add_argument("--stop-after", type=int, default=None, metavar="N",
                   help="save and stop after N iterations in this run (run again to continue)")
    t.add_argument("--device", default=None, help="cuda, cpu, ... (default: cuda if available)")
    t.add_argument("--seed", type=int, default=0)
    q = sub.add_parser("predict", help="segment a 3D image TIFF or segment_3d.py overview with a trained model")
    q.add_argument("image", type=Path)
    q.add_argument("model", type=Path)
    q.add_argument("-o", "--out", type=Path, default=Path("results_unet"))
    q.add_argument("--min-volume", type=float, default=30.0, help="smallest cell kept, µm³")
    q.add_argument("--seed-h", type=float, default=1.0, help="seed depth, µm of distance to the nearest face")
    p = ap.parse_args(argv)
    (train if p.cmd == "train" else predict)(p)


if __name__ == "__main__":
    main()
