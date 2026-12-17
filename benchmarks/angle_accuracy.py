"""Accuracy of angles_3d.py on synthetic cell pairs with known geometry.

Each case is voxelized at the Airyscan stacks' voxel size (0.29 × 0.21 × 0.21
µm), meshed with mesh_3d.py's defaults and measured with angles_3d.py's
defaults, then compared with the exact value.

    python benchmarks/angle_accuracy.py   # writes benchmarks/results/angle_accuracy.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import angles_3d as A  # noqa: E402
from mesh_3d import cell_meshes  # noqa: E402
from synthetic import doublet, doublet_angles  # noqa: E402

SPACING = (0.29, 0.21, 0.21)


def grid(half):
    return np.meshgrid(*[np.arange(-h, h, s) for h, s in zip(half, SPACING)], indexing="ij")


def curved(radius=8.0, distance=8.0, face_radius=12.0):
    z, y, x = grid((radius + 2, radius + 2, radius + distance / 2 + 2))
    union = ((x + distance / 2) ** 2 + y ** 2 + z ** 2 <= radius ** 2) | \
            ((x - distance / 2) ** 2 + y ** 2 + z ** 2 <= radius ** 2)
    inside = (x + face_radius) ** 2 + y ** 2 + z ** 2 <= face_radius ** 2
    labels = np.zeros(x.shape, np.uint16)
    labels[union & inside], labels[union & ~inside] = 1, 2
    return labels


def wedge(tip_angle, radius=8.0, half_length=9.0):
    z, y, x = grid((radius + 2, radius + 2, half_length + 2))
    slope = 1 / np.tan(np.radians(tip_angle / 2))
    body = (y ** 2 + z ** 2 <= radius ** 2) & (np.abs(x) <= half_length - slope * np.abs(y))
    labels = np.zeros(x.shape, np.uint16)
    labels[body & (x < 0)], labels[body & (x >= 0)] = 1, 2
    return labels


def measure(labels):
    meshes = dict(cell_meshes(labels, SPACING))
    frame, results = A.measure_pair(labels, SPACING, meshes[1], meshes[2], 1, 2)
    return frame, A.table(1, 2, results).set_index("plane")


def main():
    rows = []
    for radius, distance in [(8, 4), (8, 8), (8, 11.2), (6, 6), (12, 12)]:
        inside, outside = doublet_angles(radius, distance)
        _, t = measure(doublet(radius, distance, SPACING)[0])
        for plane in t.index:
            for pos in ("top", "bottom"):
                rows.append(dict(case=f"doublet R={radius} d={distance}", quantity="junction angle outside",
                                 plane=plane, true=outside, measured=t.loc[plane, f"{pos}_angle_outside"]))
                for c in ("i", "j"):
                    rows.append(dict(case=f"doublet R={radius} d={distance}", quantity="junction angle inside",
                                     plane=plane, true=inside, measured=t.loc[plane, f"{pos}_angle_in_{c}"]))
    _, t = measure(curved())
    for plane in t.index:
        rows.append(dict(case="curved face R=12", quantity="contact-face radius", plane=plane,
                         true=12.0, measured=t.loc[plane, "face_radius_um"]))
    for tip in (90, 120, 140):
        frame, t = measure(wedge(tip))
        plane = "thin" if abs(frame["thin"][1]) > 0.9 else "wide"
        for c in ("i", "j"):
            rows.append(dict(case=f"wedge {tip}°", quantity="tip angle", plane=plane, true=tip,
                             measured=t.loc[plane, f"tip_{c}_angle"]))
    df = pd.DataFrame(rows)
    df["error"] = (df.measured - df.true).round(2)
    out = ROOT / "benchmarks" / "results" / "angle_accuracy.csv"
    df.to_csv(out, index=False)
    summary = df.groupby("quantity").error.agg(
        n="size", mean_abs=lambda e: e.abs().mean(), max_abs=lambda e: e.abs().max(), bias="mean").round(2)
    print(summary.to_string())
    print(df.assign(abs_err=df.error.abs()).groupby(["quantity", "case"]).abs_err.max().round(1).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
