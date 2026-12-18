"""Accuracy of forces_3d.py on synthetic cell pairs with known tensions.

Each pair is built in mechanical equilibrium from chosen tensions and radii
(synthetic.tension_doublet: three spherical surfaces meeting at one rim,
pressures from Young–Laplace), voxelized at the Airyscan stacks' voxel size
(0.29 × 0.21 × 0.21 µm), meshed and measured with the defaults of mesh_3d.py
and angles_3d.py, and run through forces_3d.py.

    python benchmarks/force_accuracy.py   # writes benchmarks/results/force_accuracy.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import angles_3d as A  # noqa: E402
import forces_3d as F  # noqa: E402
from mesh_3d import cell_meshes  # noqa: E402
from synthetic import tension_doublet  # noqa: E402

SPACING = (0.29, 0.21, 0.21)
CASES = [  # (r1, r2, gamma_face, gamma_1, gamma_2): radii in µm, tensions relative
    (7, 9, 0.6, 1.0, 1.0), (7, 9, 0.8, 1.0, 1.0), (7, 9, 1.4, 1.0, 1.0),
    (6, 10, 1.0, 1.0, 1.0), (6, 10, 1.6, 1.0, 1.0),
    (8, 8, 1.0, 1.2, 0.8), (8, 8, 0.6, 1.1, 0.9), (7, 9, 1.2, 0.9, 1.1),
]


def main():
    rows = []
    for r1, r2, gf, g1, g2 in CASES:
        labels, truth = tension_doublet(r1, r2, gf, g1, g2, spacing=SPACING)
        meshes = dict(cell_meshes(labels, SPACING))
        _, results = A.measure_pair(labels, SPACING, meshes[1], meshes[2], 1, 2)
        _, summary = F.summarize(A.table(1, 2, results), n=200)
        s = summary.iloc[0]
        gbar = (g1 + g2) / 2
        true = dict(tension_face=gf / gbar, tension_i=g1 / gbar, tension_j=g2 / gbar,
                    dp_ij_face=truth["dp_12"] / gbar, dp_ij_tips=truth["dp_12"] / gbar,
                    p_i_outside=truth["p1"] / gbar, p_j_outside=truth["p2"] / gbar)
        for k, v in true.items():
            rows.append(dict(r1=r1, r2=r2, gamma_face=gf, gamma_1=g1, gamma_2=g2, quantity=k,
                             true=round(v, 4), measured=s[k], leftover_force=s["leftover_force"]))
        print(f"r {r1}/{r2}, γ face {gf}, free {g1}/{g2}: leftover {s['leftover_force']:.3f}")
    df = pd.DataFrame(rows)
    df["error"] = (df.measured - df.true).round(4)
    out = ROOT / "benchmarks" / "results" / "force_accuracy.csv"
    df.to_csv(out, index=False)
    # Tensions are relative (mean free surface = 1); pressures are in mean free-surface tension per µm.
    print(df.groupby("quantity", sort=False).agg(
        true_min=("true", "min"), true_max=("true", "max"),
        mean_abs_error=("error", lambda e: np.abs(e).mean()), max_abs_error=("error", lambda e: np.abs(e).max()),
        bias=("error", "mean")).round(4).to_string())
    print("leftover force: max", df.leftover_force.max())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
