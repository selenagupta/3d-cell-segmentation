"""Best seeded-watershed settings for the synthetic tissues, so that unet_accuracy.py compares the U-Net with a tuned watershed.

Segments one validation stack (seed 10^6: not a test stack of
unet_accuracy.py, and not used to train the U-Net) with segment_3d.py's
watershed over a grid of --seed-h, --seed-smooth and --tissue-factor, and
scores each result cell by cell against the truth (unet_3d.scores).

    python benchmarks/watershed_tuning.py            # writes benchmarks/results/watershed_tuning.csv
"""

import contextlib
import io
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SPACING = (0.29, 0.21, 0.21)
GRID = [*itertools.product((0.01, 0.02, 0.03, 0.05), (0.4, 0.7, 1.0), (0.35, 0.5)),
        *itertools.product((0.005, 0.01, 0.02), (1.3, 1.6), (0.35,))]


def run(setting):
    import segment_3d as S
    import unet_3d as U
    from synthetic import membrane_tissue

    seed_h, seed_smooth, tissue_factor = setting
    img, truth = membrane_tissue((64, 384, 384), SPACING, cell_um=11.0, rng=10 ** 6, faint=0.25)
    opts = S.options(["x.czi", "--seed-h", str(seed_h), "--seed-smooth", str(seed_smooth),
                      "--tissue-factor", str(tissue_factor)])
    with contextlib.redirect_stdout(io.StringIO()):
        labels = S.segment_cells(img, SPACING, opts)[0]
    s = U.scores(truth, labels, min_voxels=30 / np.prod(SPACING))
    return dict(seed_h=seed_h, seed_smooth=seed_smooth, tissue_factor=tissue_factor, **s)


def main():
    import pandas as pd

    with ProcessPoolExecutor(3) as ex:
        rows = list(ex.map(run, GRID))
    df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    out = ROOT / "benchmarks" / "results" / "watershed_tuning.csv"
    df.round(4).to_csv(out, index=False)
    print(df.head(8).round(3).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
