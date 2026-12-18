"""The Fiji macro (fiji/pair_angles.ijm) against angles_3d.py, on the same cross-sections.

Each pair is measured by angles_3d.py, its two cross-sections are written as
2D label images (0.05 µm pixels, as `--section-tifs` does), and the macro
measures those in ImageJ. Pairs: three synthetic doublets with exact angles
(two spheres pressed together, flat face), and the example pairs' sections
when their `_section.tif` files are given.

    IMAGEJ="xvfb-run -a java -jar ij-1.54p.jar" python benchmarks/fiji_vs_python.py \\
        [results/pair_87_111_angles.csv ...]

IMAGEJ is the command that runs a macro: `<IMAGEJ> -batch <macro> <args>`,
e.g. "ImageJ-linux64 --headless" for Fiji. Writes
benchmarks/results/fiji_vs_python.csv.
"""

import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import angles_3d as A  # noqa: E402
from mesh_3d import cell_meshes  # noqa: E402
from synthetic import doublet, doublet_angles  # noqa: E402

SPACING = (0.29, 0.21, 0.21)
MACRO = ROOT / "fiji" / "pair_angles.ijm"
COLUMNS = ["top_angle_in_i", "top_angle_in_j", "top_angle_outside", "bottom_angle_in_i", "bottom_angle_in_j",
           "bottom_angle_outside", "tip_i_angle", "tip_j_angle", "face_radius_um", "face_sagitta_um"]


def run_macro(section, out_csv, plane, timeout=120):
    if " " in f"{section}{out_csv}":
        raise ValueError("the macro takes paths without spaces")
    cmd = shlex.split(os.environ.get("IMAGEJ", "")) + [
        "-batch", str(MACRO), f"input={section} output={out_csv} plane={plane}"]
    if len(cmd) == 3:
        raise SystemExit("set IMAGEJ to the command that runs ImageJ, e.g. 'xvfb-run -a java -jar ij.jar'")
    subprocess.run(cmd, check=True, timeout=timeout, capture_output=True)
    return pd.read_csv(out_csv).iloc[-1]


def compare(name, sections, python_rows, tmp, truth=None):
    rows = []
    for plane, section in sections.items():
        f = run_macro(section, tmp / f"{name}_{plane}.csv", plane)
        py = python_rows.loc[plane]
        for col in COLUMNS:
            rows.append(dict(pair=name, plane=plane, quantity=col, python=float(py[col]), fiji=float(f[col]),
                             truth=(truth or {}).get(col, np.nan)))
    return rows


def synthetic_rows(tmp):
    rows = []
    for radius, distance in [(8, 4), (8, 8), (8, 11.2)]:
        labels = doublet(radius, distance, SPACING)[0]
        meshes = dict(cell_meshes(labels, SPACING))
        _, results = A.measure_pair(labels, SPACING, meshes[1], meshes[2], 1, 2)
        table = A.table(1, 2, results).set_index("plane")
        sections = {}
        for plane, r in results.items():
            sections[plane] = tmp / f"d{distance}_{plane}.tif"
            tifffile.imwrite(sections[plane], A.section_labels(r), imagej=True,
                             resolution=(20, 20), metadata=dict(unit="um"))
        inside, outside = doublet_angles(radius, distance)
        truth = {f"{pos}_angle_{k}": v for pos in ("top", "bottom")
                 for k, v in (("in_i", inside), ("in_j", inside), ("outside", outside))}
        rows += compare(f"doublet_R{radius}_d{distance}", sections, table, tmp, truth)
    return rows


def main():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        rows = synthetic_rows(tmp)
        for csv in map(Path, sys.argv[1:]):
            table = pd.read_csv(csv).set_index("plane")
            stem = csv.name.removesuffix("_angles.csv")
            sections = {plane: csv.parent / f"{stem}_{plane}_section.tif" for plane in table.index}
            rows += compare(stem, sections, table, tmp)
    df = pd.DataFrame(rows)
    df["fiji_minus_python"] = df.fiji - df.python
    df["fiji_minus_truth"] = df.fiji - df.truth
    df["python_minus_truth"] = df.python - df.truth
    out = ROOT / "benchmarks" / "results" / "fiji_vs_python.csv"
    df.round(3).to_csv(out, index=False)
    angles = df[df.quantity.str.contains("angle")]
    synth = angles[angles.pair.str.startswith("doublet") & angles.truth.notna()]
    print("junction angles on synthetic doublets, mean abs error vs exact: "
          f"Fiji {synth.fiji_minus_truth.abs().mean():.2f}°, Python {synth.python_minus_truth.abs().mean():.2f}°")
    for group, g in angles.groupby(angles.pair.str.startswith("doublet")):
        label = "synthetic" if group else "example pairs"
        print(f"{label}: Fiji - Python, all angles: mean abs {g.fiji_minus_python.abs().mean():.2f}°, "
              f"median abs {g.fiji_minus_python.abs().median():.2f}°, max {g.fiji_minus_python.abs().max():.2f}°")
    print(df[~df.quantity.str.contains("angle")].round(3).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
