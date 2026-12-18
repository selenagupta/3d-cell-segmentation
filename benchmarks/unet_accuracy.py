"""Accuracy of the 3D U-Net and of the classical seeded watershed on synthetic tissues with known cells.

Held-out synthetic stacks (seeds never used for training) at the real stacks'
voxel size, 64 × 384 × 384 voxels of 0.29 × 0.21 × 0.21 µm, segmented by:

- segment_3d.py's seeded watershed on the image (segment_cells), with its
  defaults, with the settings the example time-lapse needs
  (--seed-h 0.03 --seed-smooth 0.7 --tissue-factor 0.5), and with the best
  settings for these synthetic stacks (--seed-h 0.02 --seed-smooth 1.0, the
  best of 30 tried on a validation stack by watershed_tuning.py);
- the 3D U-Net (unet_3d.segment), with each trained model given.

Each result is scored cell by cell against the truth (unet_3d.scores; true
cells under 30 µm³, slivers cut by the stack's side, left out). Each stack is
made twice from the same seed: with a quarter of its faces 3-10 times dimmer
(as in deep or poorly stained parts of real stacks), and with none dimmed, to
show what faint faces cost each method.

    python benchmarks/unet_accuracy.py models/unet3d_synthetic.pt [more models]   # writes benchmarks/results/unet_accuracy.csv
"""

import argparse
import contextlib
import io
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SPACING = (0.29, 0.21, 0.21)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--stacks", type=int, default=4)
    ap.add_argument("--shape", type=int, nargs=3, default=[64, 384, 384])
    p = ap.parse_args()

    import pandas as pd

    import segment_3d as S
    import unet_3d as U
    from synthetic import membrane_tissue

    methods = {
        "watershed, defaults": S.options(["x.czi"]),
        "watershed, time-lapse settings": S.options(["x.czi", "--seed-h", "0.03", "--seed-smooth", "0.7",
                                                     "--tissue-factor", "0.5"]),
        "watershed, tuned on synthetic": S.options(["x.czi", "--seed-h", "0.02", "--seed-smooth", "1.0"]),
    }
    min_vox = 30 / np.prod(SPACING)
    rows = []
    for k in range(p.stacks):
        for faint in (0.25, 0.0):
            seed = 2 * 10 ** 6 + k  # training used seeds below 10^6, validation 10^6 + ...
            img, truth = membrane_tissue(tuple(p.shape), SPACING, cell_um=11.0, rng=seed, faint=faint)
            found = {}
            for name, opts in methods.items():
                t0 = time.time()
                with contextlib.redirect_stdout(io.StringIO()):
                    found[name] = (S.segment_cells(img, SPACING, opts)[0], time.time() - t0)
            for model in p.models:
                t0 = time.time()
                with contextlib.redirect_stdout(io.StringIO()):
                    found[f"3D U-Net, {model.stem}"] = (U.segment(img, SPACING, model)[0], time.time() - t0)
            for name, (labels, secs) in found.items():
                s = U.scores(truth, labels, min_voxels=min_vox)
                rows.append(dict(stack=k, faint_faces=faint, method=name, seconds=round(secs, 1), **s))
                print(f"stack {k}, faint {faint:.2f}, {name:32s} F1 {s['f1']:.2f}, IoU {s['mean_iou']:.2f}, "
                      f"merged {s['merged']}, split {s['split']}, {secs:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "benchmarks" / "results" / "unet_accuracy.csv"
    df.round(4).to_csv(out, index=False)
    summary = df.groupby(["faint_faces", "method"], sort=False)[
        ["f1", "precision", "recall", "mean_iou", "merged", "split", "seconds"]].mean().round(3)
    print(summary.to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
