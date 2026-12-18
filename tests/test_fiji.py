"""The Fiji macro on a synthetic cross-section. Runs only when IMAGEJ names an ImageJ command.

    IMAGEJ="xvfb-run -a java -jar ij.jar" poetry run pytest tests/test_fiji.py
"""

import os
import shlex
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

import angles_3d as A
from mesh_3d import cell_meshes
from synthetic import doublet, doublet_angles

SPACING = (0.29, 0.21, 0.21)
MACRO = Path(__file__).resolve().parents[1] / "fiji" / "pair_angles.ijm"

pytestmark = pytest.mark.skipif(not os.environ.get("IMAGEJ"), reason="set IMAGEJ to run the Fiji macro")


def test_macro_matches_exact_angles(tmp_path):
    radius, distance = 8.0, 11.2
    labels = doublet(radius, distance, SPACING)[0]
    meshes = dict(cell_meshes(labels, SPACING))
    _, results = A.measure_pair(labels, SPACING, meshes[1], meshes[2], 1, 2)
    section, out = tmp_path / "thin.tif", tmp_path / "thin.csv"
    tifffile.imwrite(section, A.section_labels(results["thin"]), imagej=True,
                     resolution=(20, 20), metadata=dict(unit="um"))
    cmd = shlex.split(os.environ["IMAGEJ"]) + ["-batch", str(MACRO), f"input={section} output={out} plane=thin"]
    subprocess.run(cmd, check=True, timeout=120, capture_output=True)
    row = pd.read_csv(out).iloc[0]
    inside, outside = doublet_angles(radius, distance)
    ins = row[["top_angle_in_i", "top_angle_in_j", "bottom_angle_in_i", "bottom_angle_in_j"]].to_numpy(float)
    assert np.abs(ins - inside).max() < 5
    assert abs(row["top_angle_outside"] - outside) < 8
    assert row["face_bulge"] == "flat"
